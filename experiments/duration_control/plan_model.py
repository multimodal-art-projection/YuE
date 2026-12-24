"""Experimental AR-only PEFT path. Leave the checkpoint's production API untouched."""

import re
from types import MethodType

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import varlen_attn
from yue2.modeling_yue2 import Attention, DecoderLayer, YuE2ForCausalLM

from plan_batches import PACK, pack

TARGET = r"^model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$"
CHUNK = 512


def attention(
    self, x, cos, sin, past_key_value=None, layer_idx=0, attention_mask=None, cache_position=None
):
    if attention_mask is None:  # native, unpacked parity reference
        return Attention.forward(
            self, x, cos, sin, past_key_value, layer_idx, attention_mask, cache_position
        )
    assert past_key_value is None and x.shape[0] == 1
    cu = attention_mask
    q, k, v = self.project_qkv(x, cos, sin)
    # Each song has its own causal triangle. The constant upper bound avoids
    # specializing the compiled layer for every distinct maximum song length.
    out = varlen_attn(q[0], k[0], v[0], cu, cu, PACK, PACK, is_causal=True)
    return self.o_proj(out.reshape_as(x))


def setup(model_dir):
    model = YuE2ForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = False
    cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=TARGET,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    matched = {n for n, _ in model.named_modules() if re.fullmatch(TARGET, n)}
    assert len(matched) == 196
    # Keep unused NAR and audio modules frozen on host. No active CPU operations.
    net = get_peft_model(model, cfg, autocast_adapter_dtype=False)
    assert net.get_base_model() is model and not model.is_gradient_checkpointing
    for part in (model.model.embed_tokens, model.model.norm, model.lm_head):
        part.cuda()
    for layer in model.model.layers:
        for name, part in layer.named_children():
            if not name.startswith("nar_"):
                part.cuda()
        layer.self_attn.forward = MethodType(attention, layer.self_attn)
    injected = {n for n, m in model.named_modules() if hasattr(m, "lora_A")}
    assert matched == injected
    expected = {f"{n}.lora_{ab}.default.weight" for n in matched for ab in "AB"}
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(params) == expected
    assert all(p.is_cuda and p.dtype == torch.bfloat16 for p in params.values())
    assert all(
        not p.requires_grad
        for n, p in model.named_parameters()
        if any(k in n for k in ("nar_", "norm", "embed_tokens", "lm_head"))
    )
    total = sum(p.numel() for p in model.parameters() if p.is_cuda)
    blocks = sum(p.numel() for p in model.model.layers.parameters() if p.is_cuda)
    trainable = sum(p.numel() for p in params.values())
    audit = {
        "target_modules": TARGET,
        "matched_ar": len(injected),
        "matched_nar": sum("nar_" in k for k in injected),
        "r": cfg.r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "bias": cfg.bias,
        "task_type": cfg.task_type.value,
        "trainable_params": trainable,
        "ar_path_base_params": total - trainable,
        "ar_blocks_base_params": blocks - trainable,
        "trainable_pct_ar_path": 100 * trainable / total,
        "trainable_pct_ar_blocks": 100 * trainable / blocks,
        "frozen_non_lora": True,
        "adapters": {},
    }
    return net, model, list(params.values()), audit


def set_compiled(model, forward):
    for layer in model.model.layers:
        layer.forward = MethodType(forward or DecoderLayer.forward, layer)


def hidden(model, b):
    states, cache = model.model(
        input_ids=b.ids,
        position_ids=b.positions,
        use_cache=False,
        ar_mask=None,
        attention_mask=b.cu,
    )
    assert cache is None and states.dtype == torch.bfloat16
    return states


def ce_sum(model, states, b, denominator=None):
    # idx = nonzero(labels[:, 1:] != -100), precomputed to avoid a CUDA sync.
    active = states[0, :-1].index_select(0, b.idx)
    loss = active.new_zeros((), dtype=torch.float32)
    grads = []
    for x, y in zip(active.split(CHUNK), b.y.split(CHUNK), strict=True):
        # Frozen head: free each FP32 CE graph immediately and apply the chain
        # rule once to the entire backbone. No recomputation or retained logits.
        if denominator is not None:
            x = x.detach().requires_grad_()
        value = F.cross_entropy(model.lm_head(x).float(), y, reduction="sum")
        loss += value.detach()
        if denominator is not None:
            grads.append(torch.autograd.grad(value / denominator, x)[0])
    if denominator is not None:
        active.backward(torch.cat(grads))
    return loss


def microbatch(model, b, denominator):
    return ce_sum(model, hidden(model, b), b, denominator)


@torch.no_grad()
def parity(model, songs):
    model.eval()
    pair = sorted(songs, key=lambda s: len(s.ids))
    pair = [pair[len(pair) // 3], pair[len(pair) // 2]]
    b = pack(pair).cuda()
    states = hidden(model, b)
    packed = ce_sum(model, states, b).item() / b.targets
    naive = 0.0
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for song in pair:
            s = pack([song]).cuda()
            labels = s.ids.clone()
            labels[:, : song.first] = -100
            logits = model(input_ids=s.ids, position_ids=s.positions, use_cache=False).logits
            naive += F.cross_entropy(
                logits[0, :-1].float(), labels[0, 1:], ignore_index=-100, reduction="sum"
            ).item()
            del logits
    naive /= b.targets
    # Check both directions. Only perturbing song 2 would miss an ordinary
    # concatenated causal mask that allowed song 2 to read song 1.
    n = len(pair[0].ids)
    diffs = []
    ids = b.ids
    for source, dest in [(slice(n, None), slice(None, n)), (slice(None, n), slice(n, None))]:
        b.ids = ids.clone()
        b.ids[0, source] = ids[0, source].roll(1)
        changed = hidden(model, b)
        maximum = torch.zeros((), device="cuda")
        for a, c in zip(states[0, dest].split(CHUNK), changed[0, dest].split(CHUNK), strict=True):
            maximum = torch.maximum(maximum, (model.lm_head(a) - model.lm_head(c)).abs().amax())
        diffs.append(maximum.item())
    return {
        "packed_loss": packed,
        "unpacked_loss": naive,
        "packed_vs_unpacked_loss_diff": abs(packed - naive),
        "cross_song_isolation_max_diff": max(diffs),
        "perturb_second_max_diff": diffs[0],
        "perturb_first_max_diff": diffs[1],
        "tokens": b.n,
        "targets": b.targets,
        "passed": abs(packed - naive) < 1e-3 and max(diffs) == 0,
    }
