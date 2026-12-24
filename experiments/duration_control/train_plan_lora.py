"""Phase 2B-Train. One supervised, single-device, AR-only YuE2 PEFT run."""

import argparse
import fcntl
import json
import math
import random
import re
import signal
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.utils.tensorboard import SummaryWriter

from build_qq_dataset import DATA, SEED
from plan_batches import PACK, WINDOW, load_data, make_batches, windows
from plan_model import (
    CHUNK,
    TARGET,
    DecoderLayer,
    microbatch,
    parity,
    set_compiled,
    setup,
)
from tokenize_qq import MODEL
from watch_plan import publish, utc

ROOT = Path("/workspace/yue2-exp")
RUN = "plan_lora_qq2610_v1"
EPOCHS = 3
LR = 2e-4
WARMUP = 0.05
WEIGHT_DECAY = 0.01
MAX_NORM = 1.0
BENCH_STEPS = 10


def telemetry(root, since, until):
    samples = []
    with (root / "gpu.jsonl").open() as log:
        for line in log:
            if not line.endswith("\n"):
                break  # monitor is appending
            r = json.loads(line)
            if since <= r["t"] <= until and r["util"] is not None:
                samples.append(r)
    if not samples:
        return {"gpu_samples": 0, "mean_gpu_util_pct": None}
    return {
        "gpu_samples": len(samples),
        "mean_gpu_util_pct": sum(r["util"] for r in samples) / len(samples),
        "driver_peak_used_mib": max(r["used_mib"] for r in samples),
    }


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def finite(x):
    if not math.isfinite(x):
        raise FloatingPointError("nonfinite loss or norm")
    return x


def benchmark(model, packs, train_tokens, report):
    """One cold call and ten warm packed forward/backwards, no optimizer mutations."""
    trial = packs[: BENCH_STEPS + 1]
    timed_tokens = sum(b.n for b in trial[1:])
    model.train()
    result = {
        "warm_steps": BENCH_STEPS,
        "unit": "packed forward + backward",
        "timed_tokens": timed_tokens,
        "scope": "shared decoder layer, dynamic shapes",
        "compile_tok_s": None,
        "chosen": "eager",
    }

    def measure():
        def run(b):
            model.zero_grad(set_to_none=True)
            return microbatch(model, b, b.targets) / b.targets

        start = sync_time()
        cold = run(trial[0])
        warm = sync_time()
        losses = [run(b) for b in trial[1:]]
        elapsed = sync_time() - warm
        finite(torch.stack([cold, *losses]).sum().item())
        model.zero_grad(set_to_none=True)
        return timed_tokens / elapsed, warm - start

    def timeout(*_):
        raise TimeoutError("compile budget exhausted")

    with torch.random.fork_rng(devices=[0]):
        report("benchmark_eager")
        state = torch.cuda.get_rng_state()
        rate, cold = measure()
        result.update(eager_tok_s=rate, eager_cold_s=cold, eager_projected_s=train_tokens / rate)
        report("benchmark_compile", benchmark=result)
        torch.cuda.set_rng_state(state)
        previous = signal.signal(signal.SIGALRM, timeout)
        signal.alarm(120)
        start = time.perf_counter()
        compiled = None
        try:
            compiled = torch.compile(DecoderLayer.forward, dynamic=True, fullgraph=True)
            set_compiled(model, compiled)
            rate, cold = measure()
            overhead = max(0, cold - trial[0].n / rate)
            projected = train_tokens / rate + overhead
            result.update(
                compile_tok_s=rate,
                compile_cold_s=cold,
                compile_overhead_s=overhead,
                compile_projected_s=projected,
                compile_net_tok_s=train_tokens / projected,
            )
            if projected < result["eager_projected_s"]:
                result["chosen"] = "compile"
        except (
            TimeoutError,
            torch._dynamo.exc.TorchDynamoException,
            torch._inductor.exc.InductorError,
        ) as exc:
            result.update(
                compile_error=type(exc).__name__, compile_elapsed_s=time.perf_counter() - start
            )
            print("compile trial stopped", type(exc).__name__, flush=True)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
            model.zero_grad(set_to_none=True)
            set_compiled(model, None)
    return result, compiled if result["chosen"] == "compile" else None


def save_adapter(net, directory, which, epoch, trainable):
    """Publish only a complete verified PEFT directory. Retain previous best versions."""
    destination = directory / f"{which}-epoch{epoch}"
    temp = directory / f".{which}-epoch{epoch}.building"
    temp.mkdir()
    net.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
    path = temp / "adapter_model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        allowed = {
            f"base_model.model.{n}.lora_{a}.weight"
            for n, _ in net.get_base_model().named_modules()
            if re.fullmatch(TARGET, n)
            for a in "AB"
        }
        assert len(keys) == 392 and keys == allowed
        assert all("nar_" not in k for k in keys)
        params = sum(math.prod(f.get_slice(k).get_shape()) for k in keys)
        assert trainable == params
    size = path.stat().st_size
    assert 2 * trainable <= size < 2 * trainable + 1024**2
    assert (temp / "adapter_config.json").stat().st_size > 0
    temp.rename(destination)
    link = directory / f".{which}.next"
    link.symlink_to(destination.name, target_is_directory=True)
    link.replace(directory / which)
    return {
        "path": str(directory / which),
        "epoch": epoch,
        "size_mb": size / 1e6,
        "tensors": len(keys),
        "nar_tensors": 0,
        "ar_lora_only": True,
    }


class Run:
    def __init__(self, args):
        self.dir = args.runs / RUN
        self.ckpt = args.checkpoints / RUN
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = (self.dir / "training.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.start = time.time()
        self.args = args
        self.step = 0
        self.count = self.active = self.micros = 0
        self.elapsed = self.loss_sum = 0.0
        self.eta = None
        self.slow = False
        self.results = self.dir / "results.json"
        if self.results.exists() or self.ckpt.exists():
            raise FileExistsError("Run already has outputs")
        self.ckpt.mkdir(parents=True)
        self.notes = []
        self.training = {
            "epochs": EPOCHS,
            "completed_epochs": 0,
            "total_steps": None,
            "completed_steps": 0,
            "total_wall_s": None,
            "mean_tok_s": None,
            "mean_target_tok_s": None,
            "mean_gpu_util_pct": None,
            "peak_vram_gib": None,
            "step0_val_loss_duration": None,
            "step0_val_loss_vanilla": None,
            "epoch_metrics": [],
            "best_epoch": None,
            "nan_count": 0,
            "warmup_ratio": WARMUP,
            "learning_rate": LR,
            "max_grad_norm": MAX_NORM,
            "weight_decay": WEIGHT_DECAY,
            "schedule": "cosine",
            "seed": SEED,
            "tensorboard_dir": str(self.dir),
            "active_gpus": 1,
            "assigned_gpus": 1,
            "checkpoint_dir": str(self.ckpt),
            "gpu_sample_period_s": 5,
        }
        self.opt = {
            "packing_mode": "whole songs, reset positions, causal cu_seqlens",
            "max_seq_len": PACK,
            "mask_before_lm_head": True,
            "chunk_size": CHUNK,
            "gradient_checkpointing": False,
            "attention_backend": "torch.nn.attention.varlen FlashAttention",
            "fused_adamw": True,
            "allow_tf32": True,
            "precision": "bfloat16",
            "tokens_per_step_target": WINDOW,
            "eager_vs_compile": None,
        }
        self.result = {
            "started_utc": utc(),
            "training": self.training,
            "optimizations": self.opt,
            "lora_config": {},
            "parity_check": {},
            "errors_or_notes": self.notes,
        }

    def report(self, stage, state="running", **extra):
        now = time.time()
        if torch.cuda.is_initialized():
            self.training["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        self.training.update(
            total_wall_s=now - self.start,
            completed_steps=self.step,
            processed_tokens=self.count,
            processed_target_tokens=self.active,
        )
        if self.elapsed:
            self.training.update(
                mean_tok_s=self.count / self.elapsed,
                mean_target_tok_s=self.active / self.elapsed,
                train_loss=self.loss_sum / self.active,
                train_wall_s=self.elapsed,
            )
        self.result.update(status=state, state=state, stage=stage, updated_utc=utc())
        publish(self.results, self.result)
        status = dict(
            state=state,
            stage=stage,
            step=self.step,
            updated_utc=utc(),
            total_steps=self.training["total_steps"],
            updates_since_start=self.step,
            mean_tok_s=self.training["mean_tok_s"],
            eta_s=self.eta,
            slow=self.slow,
            **extra,
        )
        publish(self.dir / "status.json", status)
        print(json.dumps(status), flush=True)

    @torch.no_grad()
    def evaluate(self, epoch):
        self.model.eval()
        set_compiled(self.model, None)
        values = {}
        for key, batches in self.val.items():
            self.report(f"val_{key}", epoch=epoch)
            summed = torch.zeros((), dtype=torch.float32, device="cuda")
            for batch in batches:
                summed.add_(microbatch(self.model, batch, None))
            mean = finite(summed.item() / sum(b.targets for b in batches))
            values["val_loss_" + key] = mean
            self.writer.add_scalar("val_loss_" + key, mean, self.step)
        self.writer.flush()
        return values

    def run(self):
        self.report("loading")
        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
        assert torch.cuda.is_bf16_supported()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        random.seed(SEED)
        self.training["total_vram_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
        summary, meta, songs = load_data(self.args.data, self.args.model)
        self.result.update(dataset=summary, tokenized=meta)
        self.net, self.model, self.params, audit = setup(self.args.model)
        self.result["lora_config"] = audit
        print(json.dumps(audit), flush=True)
        self.report("parity")
        check = parity(self.model, songs["train"])
        self.result["parity_check"] = check
        print(json.dumps(check), flush=True)
        if not check["passed"]:
            raise ValueError("parity failed")
        self.val = {
            name: [b.cuda() for b in make_batches(songs["val_" + name], 0)]
            for name in ("duration", "vanilla")
        }
        total = meta["splits"]["train"]["total"]
        self.total_tokens = total * EPOCHS
        self.total_steps = round(total / WINDOW) * EPOCHS
        self.warmup = math.ceil(self.total_steps * WARMUP)
        self.training.update(
            total_steps=self.total_steps, planned_tokens=self.total_tokens, warmup_steps=self.warmup
        )
        packs = [b.cuda() for b in make_batches(songs["train"], 1)]
        self.opt.update(packs_per_epoch=len(packs), pack_utilization=total / (len(packs) * PACK))
        val_start = sync_time()
        initial = self.evaluate(0)
        self.eval_wall = sync_time() - val_start
        self.training.update(
            {"step0_" + k: v for k, v in initial.items()}, step0_wall_s=self.eval_wall
        )
        print("step0", json.dumps(initial), flush=True)
        result, self.compiled = benchmark(self.model, packs, self.total_tokens, self.report)
        self.opt["eager_vs_compile"] = result
        if "compile_error" in result:
            self.notes.append("Compile trial unavailable: " + result["compile_error"])
        print("benchmark", json.dumps(result), flush=True)
        self.optimizer = torch.optim.AdamW(
            self.params, lr=LR, weight_decay=WEIGHT_DECAY, fused=True
        )
        self.best = math.inf
        self.train_start = time.time()
        self.eta = self.total_tokens / result[result["chosen"] + "_tok_s"] + EPOCHS * self.eval_wall
        self.training["initial_eta_s"] = self.eta
        self.report("train", epoch=1)
        for epoch in range(1, EPOCHS + 1):
            start = time.time()
            if epoch > 1:
                packs = [b.cuda() for b in make_batches(songs["train"], epoch)]
            self.epoch(epoch, windows(packs), start)
            del packs
        assert self.step == self.total_steps and self.count == self.total_tokens
        assert self.active == meta["splits"]["train"]["targets"] * EPOCHS
        assert set(audit["adapters"]) == {"best", "final"}
        self.eta = 0
        self.training["eta_s"] = 0
        self.training.update(telemetry(self.dir, self.train_start, time.time()))
        self.training["vanilla_delta_final_vs_step0"] = (
            self.training["epoch_metrics"][-1]["val_loss_vanilla"] - initial["val_loss_vanilla"]
        )
        self.writer.flush()
        self.report("complete", "ok")

    def update(self, group):
        idx = self.step + 1
        if idx <= self.warmup:
            lr = LR * idx / self.warmup
        else:
            progress = (idx - self.warmup) / (self.total_steps - self.warmup)
            lr = LR * (1 + math.cos(math.pi * progress)) / 2
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        denominator = sum(b.targets for b in group)
        losses = [microbatch(self.model, b, denominator) for b in group]
        norm = torch.nn.utils.clip_grad_norm_(self.params, MAX_NORM, foreach=True)
        loss, norm = torch.stack([torch.stack(losses).sum(), norm.float()]).tolist()
        finite(loss)
        finite(norm)
        self.optimizer.step()
        self.step = idx
        return loss, norm, lr, denominator

    def epoch(self, epoch, groups, start):
        self.model.train()
        set_compiled(self.model, self.compiled)
        total = active = 0
        summed = 0.0
        begin = sync_time()
        for group in groups:
            mark = time.perf_counter()
            value, norm, lr, n = self.update(group)
            dt = sync_time() - mark
            tokens = sum(b.n for b in group)
            total += tokens
            active += n
            summed += value
            self.count += tokens
            self.active += n
            self.micros += len(group)
            self.loss_sum += value
            self.elapsed += dt
            self.eta = (self.total_tokens - self.count) * self.elapsed / self.count + (
                EPOCHS - epoch + 1
            ) * self.eval_wall
            self.slow = (
                self.count / self.elapsed
                < self.opt["eager_vs_compile"][self.opt["eager_vs_compile"]["chosen"] + "_tok_s"]
                * 0.5
            )
            gpu = json.loads((self.dir / "gpu.json").read_text())
            stats = {
                "train_loss": value / n,
                "grad_norm": norm,
                "lr": lr,
                "tok_s": tokens / dt,
                "target_tok_s": n / dt,
                "step_wall_s": dt,
                "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            if gpu["avg60"] is not None:
                stats["rolling_gpu_util_pct"] = gpu["avg60"]
            for name, stat in stats.items():
                self.writer.add_scalar(name, stat, self.step)
            coverage = {
                "rank": 0,
                "eager_fallback_count": 0,
                "eager_fallback_reasons": {},
                "ungraphed_batches": self.micros,
                "skipped_captures": self.micros,
                "capture_reasons": {"cuda_graph_disabled": self.micros},
                "backend": self.opt["eager_vs_compile"]["chosen"],
            }
            self.training["execution"] = coverage
            record = dict(
                epoch=epoch,
                step=self.step,
                updated_utc=utc(),
                tokens=tokens,
                target_tokens=n,
                microbatches=len(group),
                **stats,
                **coverage,
            )
            with (self.dir / "updates.jsonl").open("a") as log:
                print(json.dumps(record, allow_nan=False), file=log)
            if self.step <= 3 or self.step % 10 == 0:
                self.writer.flush()
                self.training.update(telemetry(self.dir, self.train_start, time.time()))
            self.training["eta_s"] = self.eta
            self.report("train", epoch=epoch, **stats, **coverage)
        elapsed = sync_time() - begin
        values = self.evaluate(epoch)
        audit = self.result["lora_config"]
        if values["val_loss_duration"] < self.best:
            self.best = values["val_loss_duration"]
            self.training["best_epoch"] = epoch
            audit["adapters"]["best"] = save_adapter(
                self.net, self.ckpt, "best", epoch, audit["trainable_params"]
            )
        if epoch == EPOCHS:
            audit["adapters"]["final"] = save_adapter(
                self.net, self.ckpt, "final", epoch, audit["trainable_params"]
            )
        end = time.time()
        metrics = dict(
            epoch=epoch,
            train_loss=summed / active,
            **values,
            epoch_wall_s=end - start,
            train_wall_s=elapsed,
            tok_s=total / elapsed,
            target_tok_s=active / elapsed,
            tokens=total,
            target_tokens=active,
            peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
            **telemetry(self.dir, start, end),
        )
        self.training["epoch_metrics"].append(metrics)
        self.training["completed_epochs"] = epoch
        self.training.update(telemetry(self.dir, self.train_start, end))
        self.report("epoch_complete", **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    run = Run(args)
    try:
        with SummaryWriter(log_dir=str(run.dir), flush_secs=10) as run.writer:
            run.run()
    except BaseException as exc:
        if isinstance(exc, FloatingPointError):
            run.training["nan_count"] += 1
        run.notes.append("Training stopped: " + type(exc).__name__)
        run.report("error", "failed")
        raise


if __name__ == "__main__":
    main()
