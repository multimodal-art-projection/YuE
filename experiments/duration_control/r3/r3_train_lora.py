"""Whole-song varlen FlashAttention and one weighted FP32 CE denominator per update."""
import json
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from r3_common import (CHECKS, DATA, OUT, SEED, EPOCHS, STEPS_PER_EPOCH, TARGET_STEPS,
                       Progress, append, read, rows, save, utc)
from r3_protocol import annotate_r3_for_training, prompt_ids, tokenizer
import duration_planner as dp
import plan_model as pm
from plan_batches import Batch, PACK

LR = 1.5e-4


def encode(row, replay=False):
    masks = {"section": [], "closing": []}
    ids, first, w = annotate_r3_for_training(
        prompt_ids(row, tokenizer(), not replay), row["stripped_abc"], row["target_s"],
        vanilla=replay, decisions=masks, verify=False)
    assert ids[first-1] == dp.ABC_START and first > 1 and ids[-1] == dp.ABC_END
    types = np.zeros(len(w), np.uint8)
    types[masks["section"]] = 1
    types[masks["closing"]] = 2
    weights = np.asarray(w, dtype=np.float32)
    assert np.array_equal(types != 0, weights == 8.)
    return np.asarray(ids, dtype=np.int64), weights, types


@dataclass
class Weighted(Batch):
    weights: torch.Tensor
    types: torch.Tensor
    denominator: float
    sections: int
    closings: int

    def cuda(self):
        b = super().cuda()
        return Weighted(**vars(b), weights=self.weights.cuda(non_blocking=True),
                        types=self.types.cuda(non_blocking=True), denominator=self.denominator,
                        sections=self.sections, closings=self.closings)


def pack(songs):
    ids, weights, types = map(np.concatenate, zip(*songs))
    lengths = [len(x[0]) for x in songs]
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    positions = np.concatenate([np.arange(n) for n in lengths])
    labels = np.where(weights > 0, ids, -100)
    idx = np.flatnonzero(labels[1:] != -100)
    active = weights[idx+1]
    assert np.all(labels[cu[:-1]] == -100) and len(ids) <= pm.PACK
    return Weighted(torch.from_numpy(ids[None]), torch.from_numpy(positions[None]),
                    torch.from_numpy(cu), torch.from_numpy(idx), torch.from_numpy(labels[1:][idx]),
                    max(lengths), torch.from_numpy(active), torch.from_numpy(types[idx+1]),
                    float(active.sum()), int(np.sum(types == 1)), int(np.sum(types == 2)))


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


def windows(packs):
    # Partition the shuffled packs into exactly 130 nonempty windows. Pick
    # boundaries close to equal cumulative token counts, without splitting songs.
    assert len(packs) >= STEPS_PER_EPOCH
    cumulative = np.cumsum([0] + [p.n for p in packs])
    boundaries = [0]
    for i in range(1, STEPS_PER_EPOCH):
        target = cumulative[-1] * i / STEPS_PER_EPOCH
        j = int(np.searchsorted(cumulative, target))
        j -= int(cumulative[j]-target > target-cumulative[j-1])
        boundaries.append(max(boundaries[-1]+1, min(j, len(packs)-STEPS_PER_EPOCH+i)))
    boundaries.append(len(packs))
    return [packs[a:b] for a, b in zip(boundaries, boundaries[1:])]


def weighted_ce(model, states, batch, window_weight=None):
    active = states[0, :-1].index_select(0, batch.idx)
    total = active.new_zeros(3, dtype=torch.float32)
    grads = []
    for x, y, w, kind in zip(active.split(pm.CHUNK), batch.y.split(pm.CHUNK),
                             batch.weights.split(pm.CHUNK), batch.types.split(pm.CHUNK), strict=True):
        if window_weight is not None:
            x = x.detach().requires_grad_()
        ce = F.cross_entropy(model.lm_head(x).float(), y, reduction="none")
        value = (ce * w).sum()
        total[0] += value.detach()
        if window_weight is not None:
            grads.append(torch.autograd.grad(value / window_weight, x)[0])
        else:
            total[1] += (ce * (kind == 1)).sum()
            total[2] += (ce * (kind == 2)).sum()
    if window_weight is not None:
        active.backward(torch.cat(grads))
    return total


def init():
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    net, model, params, audit = pm.setup(dp.MODEL)
    assert audit["matched_ar"] == 196 and audit["matched_nar"] == 0
    assert (audit["r"], audit["lora_alpha"], audit["lora_dropout"]) == (32, 64, .05)
    return net, model, params, audit


@torch.no_grad()
def parity():
    # Two eligible full-length songs with both decisions. Native BF16 forwards
    # are independent, as are labels and the all-target reference CE.
    samples = []
    for r in rows(CHECKS / "reuse1.jsonl"):
        if 1700 <= r["sequence_tokens"] <= 2200 and r["zero_prefix"]:
            samples.append(r)
            if len(samples) == 2:
                break
    pair = [encode(r) for r in samples]
    _, model, _, audit = init()
    model.eval()
    b = pack(pair).cuda()
    states = pm.hidden(model, b)
    packed = weighted_ce(model, states, b)[0].item()/b.denominator
    ref = 0.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for x, w, _ in pair:
            ids, weights = torch.from_numpy(x).cuda(), torch.from_numpy(w).cuda()
            logits = model(input_ids=ids[None], use_cache=False).logits
            labels = ids.masked_fill(weights == 0, -100)
            ref += (F.cross_entropy(logits[0, :-1].float(), labels[1:], reduction="none")
                    * weights[1:]).sum().item()
            del logits
    ref /= sum(float(w.sum()) for _, w, _ in pair)
    n = len(pair[0][0])
    halves = [slice(None, n), slice(n, None)]
    diffs = []
    original = b.ids
    for src, dst in (halves, halves[::-1]):
        b.ids = original.clone()
        b.ids[0, src] = original[0, src].roll(1)
        diff = (pm.hidden(model, b)[0, dst] - states[0, dst]).abs().max()
        diffs.append(diff.item())
    result = dict(packed=packed, unpacked=ref, loss_diff=abs(ref-packed), ids=[r["id"] for r in samples],
                  cross_song_isolation=max(diffs), bidirectional=diffs, n_tokens=b.n,
                  section_tokens=b.sections, closing_tokens=b.closings, weight_sum=b.denominator,
                  lora=audit, target_steps=TARGET_STEPS, utc=utc())
    assert abs(ref-packed) < 1e-3 and max(diffs) == 0. and b.sections and b.closings, result
    return result


@torch.no_grad()
def validate(model, held, progress):
    pm.set_compiled(model, None)
    model.eval()
    metrics = {}
    for kind, packs in held.items():
        progress.update(operation="validation_" + kind)
        total = torch.zeros(3, device="cuda")
        for batch in packs:
            b = batch.cuda()
            total += weighted_ce(model, pm.hidden(model, b), b)
        a, sections, closings = total.tolist()
        metrics["val_loss_"+kind] = a / sum(x.denominator for x in packs)
        if kind == "duration_weighted":
            metrics["val_loss_section_decision"] = sections / sum(x.sections for x in packs)
            metrics["val_loss_closing_decision"] = closings / sum(x.closings for x in packs)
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
    assert read(folder / "adapter_config.json")["r"] == 32
    folder.rename(parent / f"epoch{epoch}")


def train():
    from torch.utils.tensorboard import SummaryWriter
    progress = Progress("train", TARGET_STEPS, "optimizer_steps")
    evidence = read(CHECKS / "parity.json")
    assert evidence["loss_diff"] < 1e-3 and evidence["cross_song_isolation"] == 0.
    assert read(OUT/"data_summary.json")["zero_leakage"]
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
    assert steps == TARGET_STEPS
    warmup = max(1, round(.05*steps))
    net, model, params, audit = init()
    assert audit == evidence["lora"]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01, fused=True)
    summary = dict(started=utc(), audit=audit, validation=[], epochs=EPOCHS, steps=steps,
                   warmup=warmup, learning_rate=LR, weight_decay=.01, max_grad_norm=1.,
                   steps_per_epoch=STEPS_PER_EPOCH, pack=pm.PACK, precision="bf16", ce="fp32",
                   total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
    step = 0
    with SummaryWriter(str(OUT / "tensorboard" / "r3_native_r32")) as writer, \
            (OUT / "train_trace.jsonl").open("x") as log:
        def evaluate(epoch):
            metrics = validate(model, held, progress)
            append(log, {**metrics, "epoch": epoch, "step": step, "utc": utc(), "operation": "validation"})
            for k, v in metrics.items():
                writer.add_scalar(k, v, step)
            writer.flush()
            summary["validation"].append(dict(epoch=epoch, step=step, **metrics))
            save(OUT / "training.json", summary)
            progress.update(step, validation=metrics)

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
                                 ungraphed_batches=len(group), capture_skipped={"torch_compile_varlen": len(group)},
                                 total_vram_gib=summary["total_vram_gib"], **detail))
                progress.update(step, **detail, rank=0, active_gpus=1, assigned_gpus=1,
                                eager_fallback_count=0, eager_fallback_reasons={},
                                ungraphed_batches=len(group), capture_skipped={"torch_compile_varlen": len(group)},
                                 total_vram_gib=summary["total_vram_gib"])
            evaluate(epoch)
            checkpoint(net, epoch)
        assert step == steps
        summary["finished"] = utc()
        save(OUT / "training.json", summary)


if __name__ == "__main__":
    train()
