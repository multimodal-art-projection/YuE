"""Option 1: Zero-training duration guardrail validation on untouched base YuE2."""

from __future__ import annotations

import datetime as dt
import gc
import json
import os
import time
import traceback
from pathlib import Path

import duration_planner as dp
import eval_duration as ed

OUT = dp.ROOT / "results_v1_base_guard"
SYM_FILE = OUT / "symbolic_base_guard.json"
RES_FILE = OUT / "base_guard_results.json"
V1_FILE = dp.ROOT / "results_v1/eval_results.json"


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def release():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


class BaseBarGuard(dp.BarGuard):
    """Native base-YuE2 bar guard: no budget/counter injection, optional % outro nudge."""

    def __init__(self, target_s, inject_outro=False):
        super().__init__(target_s)
        self.inject_outro = inject_outro
        self.seen_outro = False
        self.outro_injected_bar = None

    def line(self, line):
        if line.startswith("% ") and "outro" in line.lower():
            self.seen_outro = True
        super().line(line)

    def observe(self, token, tokenizer):
        self.feed(tokenizer.decode([token]))
        if (
            self.inject_outro
            and self.ready
            and not self.seen_outro
            and self.target is not None
            and self.target >= 16
            and max(4, self.target - 8) <= self.completed < self.target
            and not self.error
        ):
            self.seen_outro = True
            self.ready = False
            self.outro_injected_bar = self.completed
            suffix = "% outro\n"
            self.feed(suffix)
            return tokenizer.encode(suffix)
        return []

    def report(self):
        return {
            **super().report(),
            "seen_outro": self.seen_outro,
            "outro_injected_bar": self.outro_injected_bar,
        }


def controlled_base_rows(model, tokenizer, prompts, prefixes, inject_outro=False, callback=None):
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.sampling import distribution

    size = len(prompts)
    guards = [BaseBarGuard(p["target_s"], inject_outro=inject_outro) for p in prompts]
    ids = [[] for _ in prompts]
    rng = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in prompts]
    stops = [None] * size
    injected = [0] * size
    started = time.monotonic()
    capacity = dp.CONTEXT - max(map(len, prefixes))
    if capacity < dp.ABC.max_tokens:
        raise ValueError("Insufficient context for native sampling allowance")
    graph_type = BatchGraphAR if size > 1 else GraphAR
    with torch.inference_mode():
        graph = graph_type(model, prefixes, capacity)
        try:
            logits = graph.prefill()
            for step in range(dp.ABC.max_tokens):
                tokens = [0] * size
                pending = {}
                for row, guard in enumerate(guards):
                    if stops[row]:
                        continue
                    if guard.force_end():
                        stops[row] = "aligned_abc_end"
                        tokens[row] = dp.ABC_END
                        continue
                    scores = logits[row:row + 1]
                    if guard.mask_end(step, dp.ABC.max_tokens):
                        scores[:, dp.ABC_END] = -torch.inf
                    scores = distribution(scores, dp.ABC, ids[row], step, "abc")
                    token = int(torch.multinomial(scores.softmax(-1), 1, generator=rng[row]).item())
                    tokens[row] = token
                    if token == dp.ABC_END:
                        stops[row] = "sampled_abc_end" if guard.ready else "safety_valve"
                        continue
                    ids[row].append(token)
                    forced = guard.observe(token, tokenizer)
                    if forced:
                        pos = len(prefixes[row]) + len(ids[row])
                        if pos + len(forced) + dp.ABC.max_tokens - step - 1 > dp.CONTEXT:
                            raise ValueError("Forced tokens would exhaust remaining generation context")
                        pending[row] = (pos, forced)
                        ids[row].extend(forced)
                        injected[row] += len(forced)
                if callback:
                    callback("abc", sum(t != 0 for t in tokens))
                if all(stops) or step == dp.ABC.max_tokens - 1:
                    break
                if size == 1:
                    logits = graph.step(tokens[0])
                else:
                    logits = graph.step_batch(torch.tensor(tokens, device=graph.device)[:, None])
                for row, (pos, forced) in pending.items():
                    logits[row].copy_(dp.inject(graph, row, pos, forced))
        finally:
            graph.close()
    elapsed = time.monotonic() - started
    throughput = sum(map(len, ids)) / elapsed
    return [
        (
            seq,
            dict(
                **g.report(),
                end_reason=stop or "token_limit",
                injected_tokens=extra,
                output_tokens=len(seq) + int(bool(stop)),
                batch_size=size,
                execution="GraphAR+StaticKVCache" if size == 1 else "BatchGraphAR+StaticKVCache",
                seconds=elapsed,
                batch_tok_s=throughput,
            ),
            stop is None,
        )
        for seq, g, stop, extra in zip(ids, guards, stops, injected)
    ]


def check_bpe(tok):
    for prefix in ("|\n", "Z4|\n", "z32|\n"):
        full = tok.encode(prefix + "% outro\n")
        split = tok.encode(prefix) + tok.encode("% outro\n")
        if full != split:
            raise AssertionError(f"BPE boundary mismatch for {prefix!r}: {full} != {split}")
    print("BPE_OUTRO_CHECK_OK", flush=True)


def run_symbolic(model, tok, prompts, inject_outro, tier_label):
    dest = []
    while len(dest) < len(prompts):
        group = prompts[len(dest):len(dest) + 4]
        pre = [dp.prefix(p, tok, "T0") for p in group]
        budget = dp.CONTEXT - max(map(len, pre))
        n, estimate = dp.admit(model, pre, budget)
        group, pre = group[:n], pre[:n]
        t0 = time.monotonic()
        rows = controlled_base_rows(model, tok, group, pre, inject_outro=inject_outro)
        dt_s = time.monotonic() - t0
        toks = sum(len(ids) for ids, _, _ in rows)
        for p, (ids, timing, truncated) in zip(group, rows, strict=True):
            result = dp.describe(
                tok.decode(ids),
                timing=timing,
                truncated=truncated,
                prefix_tier="T0",
                checkpoint="base",
                variant=tier_label,
            )
            dest.append({**ed.fields(p), **result})
        print(
            f"{utc()} SYMBOLIC {tier_label} {len(dest)}/{len(prompts)} "
            f"valid={sum(r['abc_valid'] for r in dest[-n:])}/{n} "
            f"tok_s={toks/max(1e-3, dt_s):.1f} ({dt_s:.1f}s) "
            f"kv={estimate['kv_bytes']/2**30:.2f}GiB",
            flush=True,
        )
    return dest


def choose_winner(summary):
    t3_a = summary["Base-T3"]["overall"]
    t3_b = summary["Base-T3-Outro"]["overall"]
    # Prefer equal validity and tie-break toward Base-T3-Outro when MAE is within 0.3s
    if (
        t3_a["abc_valid_rate"] == t3_b["abc_valid_rate"]
        and t3_a["MAE_s"] is not None
        and t3_b["MAE_s"] is not None
        and abs(t3_a["MAE_s"] - t3_b["MAE_s"]) <= 0.3
    ):
        return "Base-T3-Outro"
    return ed.select({"Base-T3": summary["Base-T3"], "Base-T3-Outro": summary["Base-T3-Outro"]}, tiers=True)


class SimpleStatus:
    """Minimal status adapter compatible with eval_duration.semantic_batches/nar_batches/render."""

    def __init__(self):
        self.data = {"stage": "C", "warnings": [], "fallbacks": []}
        self.audio = 0
        self.decoded = 0

    def begin(self, stage, label, size):
        self.stage = stage
        self.label = label
        self.data["stage"] = stage

    def tick(self, *args):
        pass

    def done(self, **extra):
        print(f"{utc()} {self.stage} {self.label} {json.dumps(extra)}", flush=True)


def run_audio(prompts, winner_name, winner_rows):
    import soundfile as sf

    status = SimpleStatus()
    release()
    renders = []
    jobs = []
    for i, p in enumerate(prompts):
        if not p["render_audio"]:
            continue
        row = winner_rows[i]
        assert row["id"] == p["id"]
        if not row["abc_valid"] or not row.get("stripped_abc"):
            skip = {**ed.fields(p), "side": "base_guard", "tier": winner_name,
                    "rendered": False, "reason": row.get("error", "missing ABC")}
            renders.append(skip)
            print("Skipping", p["id"], skip["reason"], flush=True)
            continue
        jobs.append((p, {**row, "tier": winner_name}, "base_guard"))

    with dp.clean_pipeline() as pipe:
        for batch, ars in ed.semantic_batches(pipe, jobs, status):
            for j, value in ed.nar_batches(pipe, ars, status):
                p, row, side = batch[j]
                sem = value.ar.semantic
                t0 = time.monotonic()
                audio = pipe.decode(value.latents)
                decode_s = time.monotonic() - t0
                frames = len(sem.tokens)
                if audio.shape != (frames * 1920 - 64, 2) or len(value.latents) != frames:
                    raise ValueError(f"Unexpected 48 kHz output {audio.shape} for {frames} frames")
                directory = OUT / "audio" / p["id"]
                directory.mkdir(parents=True, exist_ok=False)
                sf.write(directory / "audio.flac", audio, 48000, subtype="PCM_24")
                info = sf.info(directory / "audio.flac")
                if (info.frames, info.samplerate, info.channels) != (len(audio), 48000, 2):
                    raise ValueError(f"FLAC header mismatch in {directory}")
                (directory / "score.abc").write_text(row["stripped_abc"])
                duration = len(audio) / 48000
                meta = {
                    **ed.fields(p),
                    "side": side,
                    "rendered": True,
                    "tier": winner_name,
                    "request": sem.plan.request.to_dict(),
                    "request_identity": value.ar.request_identity,
                    "T_abc": row["T_abc"],
                    "T_semantic": frames / 25,
                    "T_audio": duration,
                    "abs_error_audio_s": abs(duration - p["target_s"]),
                    "stage2_drift_s": abs(duration - row["T_abc"]),
                    "sample_rate": 48000,
                    "channels": 2,
                    "frames": len(audio),
                    "semantic_tokens": frames,
                    "semantic_truncated": sem.truncated,
                    "semantic_timing": sem.timing,
                    "nar_batch": value.batch_size,
                    "nar_s": value.seconds,
                    "decode_s": decode_s,
                    "path": str(directory.relative_to(OUT)),
                }
                write(directory / "meta.json", meta)
                meta.pop("request")
                renders.append(meta)
                print(
                    f"{utc()} AUDIO {p['id']} tgt={p['target_s']}s "
                    f"abc={row['T_abc']:.1f}s aud={duration:.1f}s "
                    f"err={duration - p['target_s']:+.1f}s drift={abs(duration - row['T_abc']):.2f}s",
                    flush=True,
                )

    return dict(
        winner=winner_name,
        renders=renders,
        summary=ed.splits(renders, audio=True),
        complete_rendered=sum(r["rendered"] for r in renders),
        warnings=status.data["warnings"],
        fallbacks=status.data["fallbacks"],
    )


def main():
    import sys
    import torch
    from yue2.tokenization_yue2 import YuE2TextTokenizer

    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = YuE2TextTokenizer(dp.MODEL / "qwen.tiktoken")
    check_bpe(tok)
    if "--check-only" in sys.argv[1:]:
        return

    if (OUT / "audio").exists():
        raise FileExistsError(f"Output audio dir already exists: {OUT / 'audio'}")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected single BF16 CUDA device")
    torch.cuda.set_per_process_memory_fraction(27 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    started = utc()
    t_start = time.monotonic()
    prompts = json.loads(dp.PROMPTS.read_text())

    # Stage 1: Untouched base YuE2 symbolic variants (Base-T2/T3 and Base-T2/T3-Outro)
    model = dp.base_model()
    assert not any(hasattr(m, "lora_A") for m in model.modules()), "Base model must have zero LoRA"
    tiers = {}
    summary = {}
    tiers["Base-T2"] = run_symbolic(model, tok, prompts, inject_outro=False, tier_label="Base-T2")
    tiers["Base-T3"] = [{**ed.fields(p), **dp.polish(r, p["target_s"])} for p, r in zip(prompts, tiers["Base-T2"], strict=True)]
    tiers["Base-T2-Outro"] = run_symbolic(model, tok, prompts, inject_outro=True, tier_label="Base-T2-Outro")
    tiers["Base-T3-Outro"] = [{**ed.fields(p), **dp.polish(r, p["target_s"])} for p, r in zip(prompts, tiers["Base-T2-Outro"], strict=True)]
    del model
    release()

    for name in ("Base-T2", "Base-T3", "Base-T2-Outro", "Base-T3-Outro"):
        summary[name] = ed.splits(tiers[name])
        o = summary[name]["overall"]
        print(
            f"SUMMARY {name:14s}: valid={o['n_valid']}/{o['n']} "
            f"MAE={o['MAE_s']:.2f}s MAPE={o['MAPE_pct']:.1f}% "
            f"<=5s={o['within_5s_rate']*100:.1f}% <=10%={o['within_10pct_rate']*100:.1f}% "
            f"rest={o['mean_rest_ratio']*100:.1f}% v_rest={o['mean_vocal_rest_ratio']*100:.1f}%",
            flush=True,
        )

    winner = choose_winner(summary)
    print(f"WINNER_SYMBOLIC: {winner}", flush=True)
    write(SYM_FILE, dict(started_utc=started, updated_utc=utc(), winner=winner, summary=summary, tiers=tiers))

    # Stage 2: 12-song 48 kHz stereo audio renders on untouched base YuE2 pipeline
    audio = run_audio(prompts, winner, tiers[winner])
    ao = audio["summary"]["overall"]
    print(
        f"SUMMARY AUDIO {winner}: {ao['n_valid']}/{ao['n']} "
        f"MAE_audio={ao['MAE_audio_s']:.2f}s MAPE={ao['MAPE_audio_pct']:.1f}% "
        f"<=5s={ao['within_5s_audio_rate']*100:.1f}% <=10%={ao['within_10pct_audio_rate']*100:.1f}% "
        f"drift={ao['mean_stage2_drift_s']:.2f}s",
        flush=True,
    )

    comparison = {}
    if V1_FILE.exists():
        v1 = json.loads(V1_FILE.read_text())
        comparison = {
            "symbolic": {
                "T0": v1["stage_b"]["summary"]["T0"]["overall"],
                "LoRA-T1": v1["stage_b"]["summary"]["T1"]["overall"],
                "LoRA-T2": v1["stage_b"]["summary"]["T2"]["overall"],
                "LoRA-T3": v1["stage_b"]["summary"]["T3"]["overall"],
                **{k: summary[k]["overall"] for k in ("Base-T2", "Base-T3", "Base-T2-Outro", "Base-T3-Outro")},
            },
            "audio": {
                "T0": v1["stage_c"]["summary"]["t0"]["overall"],
                "LoRA-T3": v1["stage_c"]["summary"]["controlled"]["overall"],
                winner: ao,
            },
        }

    results = dict(
        status="ok",
        started_utc=started,
        completed_utc=utc(),
        wall_s=round(time.monotonic() - t_start, 2),
        winner=winner,
        symbolic_summary=summary,
        audio=audio,
        comparison=comparison,
    )
    write(RES_FILE, results)
    print(f"COMPLETE wall_s={results['wall_s']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        write(RES_FILE, dict(status="failed", utc=utc(), error=repr(exc)))
        raise
