"""Decision-weighted varlen FlashAttention LoRA on whole native songs."""
import json
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from r2_common import CHECKS, DATA, OUT, SEED, Progress, append, read, save, utc
from r2_protocol import annotate_abc_for_training
import duration_planner as dp
import plan_model as pm
from plan_batches import Batch, PACK, WINDOW, windows
from r2_adapter import setup

LR = 8e-5
EPOCHS = 3


def encode(row, replay=False):
    ids, first, weights = annotate_abc_for_training(
        row["stripped_abc"], row["target_s"], requested_tags=row["style"],
        lyrics=row["lyrics"], vanilla=replay)
    assert ids[first-1] == dp.ABC_START and first > 1 and ids[-1] == dp.ABC_END
    return np.asarray(ids, dtype=np.int64), np.asarray(weights, dtype=np.float32)


@dataclass
class Weighted(Batch):
    weights: torch.Tensor
    denominator: float
    decisions: int

    def cuda(self):
        b = super().cuda()
        return Weighted(**vars(b), weights=self.weights.cuda(non_blocking=True),
                        denominator=self.denominator, decisions=self.decisions)


def pack(songs):
    ids, weights = map(np.concatenate, zip(*songs))
    lengths = [len(x) for x, _ in songs]
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    positions = np.concatenate([np.arange(n) for n in lengths])
    labels = np.where(weights > 0, ids, -100)
    idx = np.flatnonzero(labels[1:] != -100)
    active = weights[idx+1]
    assert np.all(labels[cu[:-1]] == -100) and len(ids) <= pm.PACK
    return Weighted(torch.from_numpy(ids[None]), torch.from_numpy(positions[None]),
                    torch.from_numpy(cu), torch.from_numpy(idx), torch.from_numpy(labels[1:][idx]),
                    max(lengths), torch.from_numpy(active), float(active.sum()),
                    int(np.sum(active == 3.5)))


def batches(items, epoch):
    rng = random.Random(SEED + epoch)
    order = list(items)
    rng.shuffle(order)
    order.sort(key=lambda s: -len(s[0]))
    bins, free = [], []
    for song in order:
        n = len(song[0])
        k = next((i for i, size in enumerate(free) if n <= size), len(bins))
        if k == len(bins):
            bins.append([])
            free.append(max(PACK, n))
        bins[k].append(song)
        free[k] -= n
    rng.shuffle(bins)
    for group in bins:
        rng.shuffle(group)
    return [pack(group) for group in bins]


def weighted_ce(model, states, batch, window_weight=None):
    """Apply the head's gradient chunkwise, keeping just the backbone graph live."""
    active = states[0, :-1].index_select(0, batch.idx)
    total = active.new_zeros(2, dtype=torch.float32)
    grads = []
    for x, y, w in zip(active.split(pm.CHUNK), batch.y.split(pm.CHUNK),
                       batch.weights.split(pm.CHUNK), strict=True):
        if window_weight is not None:
            x = x.detach().requires_grad_()
        ce = F.cross_entropy(model.lm_head(x).float(), y, reduction="none")
        value = (ce * w).sum()
        total[0] += value.detach()
        if window_weight is not None:
            grads.append(torch.autograd.grad(value / window_weight, x)[0])
        else:
            total[1] += (ce * (w == 3.5)).sum()
    if window_weight is not None:
        active.backward(torch.cat(grads))
    return total


def init():
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    return setup(dp.MODEL)


def short_attention_parity(model, songs):
    """Isolate packing at its owning boundary, keeping dense BF16 GEMMs identical.

    On Blackwell, small M selects a different GEMM reduction and short SDPA
    selects a different attention kernel. Run one independent FlashAttention
    per song as a reference, without changing the actual training precision.
    """
    from unittest.mock import patch
    b = pack(songs).cuda()
    spans = [(len(x), torch.tensor([0, len(x)], device="cuda", dtype=torch.int32))
             for x, _ in songs]
    flash = pm.varlen_attn

    def per_song(q, k, v, *_args, **kw):
        out, start = [], 0
        for n, cu in spans:
            sl = slice(start, start+n)
            out.append(flash(q[sl], k[sl], v[sl], cu, cu, pm.PACK, pm.PACK, **kw))
            start += n
        return torch.cat(out)

    states = pm.hidden(model, b)
    loss = weighted_ce(model, states, b)[0].item()/b.denominator
    with patch.object(pm, "varlen_attn", per_song):
        reference = pm.hidden(model, b)
    total = 0.
    for (x, w), h in zip(songs, reference[0].split([n for n, _ in spans])):
        ce = F.cross_entropy(model.lm_head(h[:-1]).float(), torch.from_numpy(x[1:]).cuda(),
                             reduction="none")
        total += (ce * torch.from_numpy(w[1:]).cuda()).sum().item()
    diff = abs(loss - total/b.denominator)
    assert diff < 1e-3 and torch.equal(states, reference), diff
    return dict(loss_diff=diff, independent_attention_identical=True, tokens=b.n)


@torch.no_grad()
def parity():
    """Independent native forward and full-label CE against masked packed CE."""
    samples = read(CHECKS / "smoke_songs.json")
    songs = [encode(dict(r, target_s=round(r["T_abc"]))) for r in samples]
    # Use the entire training-eligible smoke subset for the end-to-end native
    # comparison. Additionally test short rejected scores with fixed GEMM shapes.
    from r2_filters import rejection
    pair = [song for r, song in zip(samples, songs) if not rejection(r)]
    assert len(pair) >= 2
    pair = pair[:2]
    _, model, _, audit = init()
    model.eval()
    b = pack(pair).cuda()
    states = pm.hidden(model, b)
    packed = weighted_ce(model, states, b)[0].item() / b.denominator
    ref = 0.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for ids, weights in pair:
            ids = torch.from_numpy(ids).cuda()
            weights = torch.from_numpy(weights).cuda()
            logits = model(input_ids=ids[None], use_cache=False).logits
            labels = ids.masked_fill(weights == 0, -100)
            ref += (F.cross_entropy(logits[0, :-1].float(), labels[1:], reduction="none")
                    * weights[1:]).sum().item()
            del logits
    ref /= sum(float(w.sum()) for _, w in pair)
    n = len(pair[0][0])
    halves = [slice(None, n), slice(n, None)]
    diffs = []
    original = b.ids
    for src, dst in (halves, halves[::-1]):
        b.ids = original.clone()
        b.ids[0, src] = original[0, src].roll(1)
        diff = (pm.hidden(model, b)[0, dst] - states[0, dst]).abs().max()
        diffs.append(diff.item())
    short = sorted(songs, key=lambda s: len(s[0]))[:2]
    extra = short_attention_parity(model, short)
    result = dict(packed=packed, unpacked=ref, loss_diff=abs(ref-packed), short=extra,
                  cross_song_isolation=max(diffs), bidirectional=diffs, n_tokens=b.n,
                  decision_tokens=b.decisions, weight_sum=b.denominator, lora=audit, utc=utc())
    assert abs(ref-packed) < 1e-3 and max(diffs) == 0. and b.decisions, result
    return result


@torch.no_grad()
def validate(model, held, progress):
    pm.set_compiled(model, None)
    model.eval()
    metrics = {}
    for kind, packs in held.items():
        progress.update(operation="validation_" + kind)
        total = torch.zeros(2, device="cuda")
        for batch in packs:
            b = batch.cuda()
            total += weighted_ce(model, pm.hidden(model, b), b)
        a, d = total.tolist()
        metrics["val_loss_"+kind] = a / sum(x.denominator for x in packs)
        if kind == "duration_weighted":
            metrics["val_loss_decision_only"] = d / sum(x.decisions for x in packs)
    assert all(math.isfinite(v) for v in metrics.values())
    return metrics


def checkpoint(net, epoch):
    from safetensors import safe_open
    parent = OUT / "checkpoints"
    folder = parent / f".epoch{epoch}.tmp"
    folder.mkdir(parents=True)
    net.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    with safe_open(folder / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        assert len(f.keys()) == 392 and all(".lora_" in k and "nar_" not in k for k in f.keys())
    assert read(folder / "adapter_config.json")["r"] == 16
    folder.rename(parent / f"epoch{epoch}")


def train():
    from torch.utils.tensorboard import SummaryWriter
    progress = Progress("train", 0, "optimizer_steps")
    evidence = read(CHECKS / "parity.json")
    assert evidence["loss_diff"] < 1e-3 and evidence["cross_song_isolation"] == 0.
    with (DATA / "train.jsonl").open() as f:
        songs = [encode(r, r["replay"]) for r in map(json.loads, f)]
    with (DATA / "val.jsonl").open() as f:
        val = list(map(json.loads, f))
    held = {name: [encode(r, vanilla) for r in val]
            for name, vanilla in [("duration_weighted", False), ("vanilla", True)]}
    # A long song occupies a single pack, never crop a score to the packing target.
    pm.PACK = max(PACK, max(len(x[0]) for seq in [songs, *held.values()] for x in seq))
    held = {k: batches(v, 0) for k, v in held.items()}
    groups = [windows(batches(songs, epoch)) for epoch in range(1, EPOCHS+1)]
    progress.total = steps = sum(map(len, groups))
    warmup = max(1, round(.05*steps))
    net, model, params, audit = init()
    assert audit == evidence["lora"]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01, fused=True)
    summary = dict(started=utc(), audit=audit, validation=[], epochs=EPOCHS, steps=steps,
                   warmup=warmup, learning_rate=LR, weight_decay=.01, max_grad_norm=1.,
                   batch_tokens=WINDOW, pack=pm.PACK, precision="bf16", ce="fp32",
                   total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
    step = 0
    with SummaryWriter(str(OUT / "tensorboard" / "r2_native_r16")) as writer, \
            (OUT / "updates.jsonl").open("x") as log:
        def evaluate(epoch):
            metrics = validate(model, held, progress)
            for k, v in metrics.items():
                writer.add_scalar(k, v, step)
            writer.flush()
            summary["validation"].append(dict(epoch=epoch, step=step, **metrics))
            save(OUT / "training.json", summary)
            progress.update(step, validation=metrics)

        evaluate(0)
        compiled = torch.compile(pm.DecoderLayer.forward, dynamic=True, fullgraph=True)
        for epoch, epoch_groups in enumerate(groups, 1):
            model.train()
            pm.set_compiled(model, compiled)
            progress.update(operation="compile" if epoch == 1 else "train", epoch=epoch)
            for group in epoch_groups:
                started = time.perf_counter()
                step += 1
                lr = (LR*step/warmup if step <= warmup else LR*.5*(
                    1 + math.cos(math.pi*(step-warmup)/(steps-warmup))))
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                denominator = sum(b.denominator for b in group)
                loss = torch.zeros((), device="cuda")
                tokens = sum(b.n for b in group)
                for cpu in group:
                    b = cpu.cuda()
                    loss += weighted_ce(model, pm.hidden(model, b), b, denominator)[0]
                norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True, error_if_nonfinite=True)
                ce, norm = torch.stack([loss/denominator, norm.float()]).tolist()
                if not math.isfinite(ce):
                    raise FloatingPointError("non-finite train loss")
                optimizer.step()
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
                metrics = dict(train_loss=ce, grad_norm=norm, lr=lr, tok_s=tokens/wall,
                               peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
                for k, v in metrics.items():
                    writer.add_scalar(k, v, step)
                detail = dict(operation="train", epoch=epoch, step_s=wall, weight_sum=denominator,
                              tokens=tokens, warmup=step <= warmup, **metrics)
                append(log, dict(utc=utc(), step=step, rank=0, active_gpus=1, assigned_gpus=1,
                                 eager_fallback_count=0, eager_fallback_reasons={},
                                 ungraphed_batches=0, total_vram_gib=summary["total_vram_gib"], **detail))
                progress.update(step, **detail, rank=0, active_gpus=1, assigned_gpus=1,
                                eager_fallback_count=0, eager_fallback_reasons={},
                                ungraphed_batches=0, total_vram_gib=summary["total_vram_gib"])
            checkpoint(net, epoch)
            evaluate(epoch)
        assert step == steps
        summary["finished"] = utc()
        save(OUT / "training.json", summary)


if __name__ == "__main__":
    train()
