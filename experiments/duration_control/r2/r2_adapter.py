"""Round 2 AR-only LoRA. Adapter setup follows plan_model.setup with r=16."""

import re
from types import MethodType

import torch
from peft import LoraConfig, TaskType, get_peft_model
from yue2.modeling_yue2 import YuE2ForCausalLM

from plan_model import TARGET, attention


def setup(model_dir):
    model = YuE2ForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = False
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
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
