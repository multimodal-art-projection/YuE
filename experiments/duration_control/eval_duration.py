"""Single-writer Phase 2B inference selection, symbolic evaluation and paired renders."""

from __future__ import annotations

import datetime as dt
import gc
import json
import os
import subprocess
import time
import traceback
from pathlib import Path
from statistics import fmean

import duration_planner as dp

OUT = dp.ROOT / "results_v1"
BUCKETS = (45, 75, 105, 150, 210, 270)
EPOCHS = ("best-epoch1", "best-epoch2", "best-epoch3")
A_FILE = OUT / "stage_a_epoch_sweep.json"
B_FILE = OUT / "stage_b_symbolic.json"
C_FILE = OUT / "stage_c_audio.json"


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def mean(values):
    return fmean(values) if values else None


def summarize(rows, audio=False):
    key = "T_audio" if audio else "T_abc"
    valid = [r for r in rows if (r.get("rendered") if audio else r["abc_valid"])]
    errors = [abs(r[key] - r["target_s"]) for r in valid]
    frac = [e / r["target_s"] for e, r in zip(errors, valid)]
    n = len(valid)
    out = dict(n=len(rows), n_valid=n)
    if audio:
        return dict(**out, n_skipped=len(rows)-n, MAE_audio_s=mean(errors),
                    MAPE_audio_pct=mean([100*x for x in frac]),
                    within_5s_audio_rate=mean([e <= 5 for e in errors]),
                    within_10pct_audio_rate=mean([x <= .1 for x in frac]),
                    mean_stage2_drift_s=mean([abs(r["T_audio"] - r["T_abc"]) for r in valid]))
    bpms = [r["bpm"] for r in valid]
    return dict(**out, abc_valid_rate=n / len(rows) if rows else None,
                MAE_s=mean(errors), MAPE_pct=mean([100*x for x in frac]),
                within_5s_rate=mean([e <= 5 for e in errors]),
                within_10pct_rate=mean([x <= .1 for x in frac]),
                mean_rest_ratio=mean([r["rest_ratio"] for r in valid]),
                mean_vocal_rest_ratio=mean([r["vocal_rest_ratio"] for r in valid]),
                mean_ins_rest_ratio=mean([r["ins_rest_ratio"] for r in valid]),
                bpm=mean(bpms), bpm_range=[min(bpms), max(bpms)] if bpms else None)


def splits(rows, audio=False):
    def stats(group):
        return summarize(group, audio)
    return dict(overall=stats(rows),
                qq_heldout=stats([r for r in rows if r["group"] == "qq_heldout"]),
                rich_ood=stats([r for r in rows if r["group"] == "rich_ood"]),
                stress_cases=stats([r for r in rows if r["is_stress"]]),
                per_bucket={str(b): stats([r for r in rows if r["bucket_s"] == b])
                            for b in BUCKETS})


def select(summary, tiers=False):
    values = {k: v["overall"] for k, v in summary.items()}
    floor = min(.90, max(v["abc_valid_rate"] for v in values.values()))
    eligible = [k for k, v in values.items() if v["abc_valid_rate"] >= floor]

    def key(k):
        v = values[k]
        return (v["MAE_s"] if v["MAE_s"] is not None else float("inf"),
                -(v["within_5s_rate"] or 0) if tiers else 0)
    return min(eligible, key=key)


def fields(p):
    return {k: p[k] for k in ("id", "target_s", "bucket_s", "group", "language",
                              "is_stress", "stress_type", "seed", "render_audio")}


class Progress:
    def __init__(self):
        self.start = time.monotonic()
        self.work = sum(BUCKETS) * 4
        self.symbolic = self.ar_seconds = self.tokens = self.audio = self.decoded = 0
        self.data = dict(status="running", state="running", stage="A", pid=os.getpid(),
                         started_utc=utc(), step=0, warnings=[], fallbacks=[])
        self.begin("A", "loading", 0)

    def begin(self, stage, label, size):
        self.batch_start = self.last = time.monotonic()
        self.count = 0
        self.data.update(stage=stage, operation=label, batch_size=size, batch_tokens=0,
                         batch_tok_s=None)
        self.update()

    def tick(self, *args):
        self.count += 1
        if self.count % 64 == 0 and time.monotonic() - self.last >= 5:
            self.update()

    def controlled_tick(self, phase, count):
        self.count += count
        if time.monotonic() - self.last >= 5:
            self.update()

    def update(self, **extra):
        now = self.last = time.monotonic()
        elapsed = now - self.start
        speed = self.tokens / self.ar_seconds if self.ar_seconds else 0
        # Estimate only. Replace the initial ABC token density with this run's observed density.
        density = self.tokens / self.symbolic if self.symbolic else 11
        remaining = max(0, 5*self.work - self.symbolic) * density
        remaining += 25 * max(0, self.work - self.audio)
        eta = remaining / (speed or 179) + max(0, self.work - self.decoded) * .10
        self.data.update(updated_utc=utc(), elapsed_s=round(elapsed, 2),
                         batch_tokens=self.count,
                         batch_tok_s=round(self.count / max(.001, now-self.batch_start), 2),
                         symbolic_tok_s=round(speed, 2), eta_s=round(eta), **extra)
        write(OUT / "eval_status.json", self.data)

    def done(self, **extra):
        self.data["step"] += 1
        self.update(**extra)
        print(utc(), self.data["stage"], self.data["operation"], json.dumps(extra), flush=True)


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def plans(model, tok, prompts, tier, label, dest, checkpoint, status):
    while len(dest) < len(prompts):
        group = prompts[len(dest):len(dest) + (4 if tier == "T2" else 8)]
        pre = [dp.prefix(p, tok, tier) for p in group]
        budget = dp.CONTEXT - max(map(len, pre)) if tier == "T2" else dp.ABC.max_tokens
        n, estimate = dp.admit(model, pre, budget)
        group, pre = group[:n], pre[:n]
        status.begin(status.data["stage"], label, n)
        start = time.monotonic()
        if tier == "T2":
            rows = dp.controlled_rows(model, tok, group, pre, status.controlled_tick)
        else:
            rows = dp.native_rows(model, pre, dp.ABC, [p["seed"] for p in group], "abc", status.tick)
        seconds = time.monotonic() - start
        tokens = sum(len(ids) for ids, _, _ in rows)
        status.symbolic += sum(p["target_s"] for p in group)
        status.ar_seconds += seconds
        status.tokens += tokens
        for p, (ids, timing, truncated) in zip(group, rows, strict=True):
            result = dp.describe(tok.decode(ids), timing=timing, truncated=truncated,
                                 prefix_tier=tier, checkpoint=label)
            dest.append(dict(**fields(p), **result))
        valid = [r["id"] for r in dest[-n:] if r["abc_valid"]]
        batch = dict(label=label, n=n, completed=len(dest), valid=len(valid), valid_ids=valid,
                     seconds=round(seconds, 3), content_tokens=tokens, tok_s=round(tokens/seconds, 2),
                     admission=estimate, truncated=sum(r[-1] for r in rows))
        status.data.setdefault("first_batch", batch)
        checkpoint()
        status.done(last_batch=batch)


def stage_a(tok, prompts, status):
    a = dict(epochs={}, summary={}, warnings=[])
    for epoch in EPOCHS:
        status.begin("A", "load " + epoch, 0)
        model = dp.merge(dp.attach(dp.base_model(), epoch))
        rows = a["epochs"][epoch] = []
        plans(model, tok, prompts, "T1", epoch, rows, lambda: write(A_FILE, a), status)
        del model
        release()
        s = a["summary"][epoch] = splits(rows)
        if s["overall"]["abc_valid_rate"] < .70:
            a["warnings"].append(epoch + " abc_valid_rate < 0.70")
        qq_mae = s["qq_heldout"]["MAE_s"]
        if qq_mae is not None and qq_mae > 40:
            a["warnings"].append(epoch + " QQ MAE_s > 40")
        status.data["warnings"] = a["warnings"]
        write(A_FILE, a)
        status.update(epoch=epoch, epoch_metrics=s["overall"])
    a["best_inference_epoch"] = select(a["summary"])
    write(A_FILE, a)
    status.done(best_inference_epoch=a["best_inference_epoch"])
    return a


def stage_b(tok, prompts, a, status, resume=False):
    best = a["best_inference_epoch"]
    if resume and B_FILE.exists():
        b = json.loads(B_FILE.read_text())
        rows = b["tiers"]
        rows.setdefault("T3", [])
        if (b.get("best_inference_epoch") == best
                and len(rows.get("T0", [])) == len(prompts)
                and len(rows.get("T1", [])) == len(prompts)
                and len(rows.get("T2", [])) == len(prompts)):
            for tier in ("T0", "T1", "T2"):
                b["summary"][tier] = splits(rows[tier])
            rows["T3"] = []
            status.begin("B", "T3", len(prompts))
            for p, r in zip(prompts, rows["T2"], strict=True):
                rows["T3"].append({**fields(p), **dp.polish(r, p["target_s"])})
            b["summary"]["T3"] = splits(rows["T3"])
            best_tier = select({k: b["summary"][k] for k in ("T1", "T2", "T3")}, tiers=True)
            b["best_controlled_tier"] = best_tier
            write(B_FILE, b)
            status.done(best_controlled_tier=best_tier, resumed_stage_b=True)
            return b
    rows = dict(T0=[], T1=a["epochs"][best], T2=[], T3=[])
    b = dict(tiers=rows, summary={"T1": a["summary"][best]}, best_inference_epoch=best)
    for tier in ("T0", "T2"):
        status.begin("B", "load " + tier, 0)
        model = dp.base_model()
        if tier == "T2":
            model = dp.merge(dp.attach(model, best))
        label = "base" if tier == "T0" else best + "/T2"
        plans(model, tok, prompts, tier, label, rows[tier], lambda: write(B_FILE, b), status)
        del model
        release()
        b["summary"][tier] = splits(rows[tier])
        write(B_FILE, b)
    status.begin("B", "T3", len(prompts))
    for p, r in zip(prompts, rows["T2"], strict=True):
        rows["T3"].append({**fields(p), **dp.polish(r, p["target_s"])})
    b["summary"]["T3"] = splits(rows["T3"])
    best_tier = select({k: b["summary"][k] for k in ("T1", "T2", "T3")}, tiers=True)
    b["best_controlled_tier"] = best_tier
    write(B_FILE, b)
    status.done(best_controlled_tier=best_tier)
    return b


def semantic_batches(pipe, jobs, status):
    import torch
    from yue2.pipeline import ARResult, SemanticResult
    from yue2.protocol import CODEC_OFFSET
    from yue2.storage import identity

    sampling = pipe.generation_config.semantic
    model = pipe._load_model()
    cursor = 0
    while cursor < len(jobs):
        batch = jobs[cursor:cursor+8]
        plans = [pipe.plan(request=dp.vanilla(p, row["stripped_abc"])) for p, row, _ in batch]
        prefixes = [plan.prefix for plan in plans]
        n, estimate = dp.admit(model, prefixes, sampling.max_tokens)
        batch, plans = batch[:n], plans[:n]
        status.begin("C", "semantic", n)
        started = time.perf_counter()
        fallback = False
        try:
            result = dp.native_rows(model, prefixes[:n], sampling, [x.request.seed for x in plans],
                                    "semantic", status.tick)
        except torch.OutOfMemoryError:
            if n == 1:
                raise
            fallback = True
        if fallback:
            release()
            status.data["fallbacks"].append(dict(operation="semantic", cursor=cursor, n=n, reason="OOM"))
            result = [dp.native_rows(model, [x.prefix], sampling, [x.request.seed],
                                     "semantic", status.tick)[0] for x in plans]
        ars = []
        for plan, (ids, timing, truncated) in zip(plans, result, strict=True):
            if not ids:
                raise ValueError("Empty semantic generation for " + plan.request.id)
            if truncated:
                status.data["warnings"].append("semantic token limit " + plan.request.id)
            semantic = SemanticResult(plan, [t-CODEC_OFFSET for t in ids], timing, truncated)
            config = pipe.effective_config(plan.request)
            rid = identity(dict(request=plan.request.to_dict(), config=config, weights=pipe.weights))
            ars.append(ARResult(semantic, config, rid, started))
        cursor += n
        status.audio += sum(p["target_s"] for p, _, _ in batch)
        status.done(semantic_completed=cursor, semantic_tok_s=round(
            sum(len(ar.semantic.tokens) for ar in ars)/(time.perf_counter()-started), 2),
            semantic_batch=1 if fallback else n, semantic_kv_bytes=estimate["kv_bytes"])
        yield batch, ars


def nar_batches(pipe, ars, status):
    import torch
    from yue2.pipeline import NARResult

    cursor = 0
    while cursor < len(ars):
        chunk = ars[cursor:]
        while len(chunk) > 1 and not pipe.nar_batch_admission(chunk)["allowed"]:
            chunk = chunk[:-1]
        status.begin("C", "NAR", len(chunk))
        values = None
        if len(chunk) > 1:
            try:
                values = pipe.generate_nar_batch(chunk)
            except (torch.OutOfMemoryError, MemoryError) as exc:
                status.data["fallbacks"].append(dict(operation="NAR", cursor=cursor, n=len(chunk),
                                                      reason=str(exc)[:300]))
        if values is None:
            if len(chunk) > 1:
                release()
            values = []
            for ar in chunk:
                start = time.monotonic()
                latents = pipe.synthesize(ar.semantic)
                values.append(NARResult(ar, latents, time.monotonic()-start, 1))
        if len(values) != len(chunk):
            raise ValueError("NAR returned a partial batch")
        for value in values:
            if isinstance(value, Exception):
                raise value
        status.done(nar_batch=values[0].batch_size, nar_seconds=round(values[0].seconds, 3))
        for value in values:
            yield cursor, value
            cursor += 1


def render(pipe, p, row, side, value, status):
    import soundfile as sf

    sem = value.ar.semantic
    status.begin("C", "decode " + p["id"] + "/" + side, 1)
    started = time.monotonic()
    audio = pipe.decode(value.latents)
    seconds = time.monotonic() - started
    frames = len(sem.tokens)
    if audio.shape != (frames * 1920 - 64, 2) or len(value.latents) != frames:
        raise ValueError(f"Unexpected 48 kHz output {audio.shape} for {frames} frames")
    directory = OUT / "audio_pairs" / p["id"] / side
    directory.mkdir(parents=True, exist_ok=False)
    sf.write(directory / "audio.flac", audio, 48000, subtype="PCM_24")
    info = sf.info(directory / "audio.flac")
    if (info.frames, info.samplerate, info.channels) != (len(audio), 48000, 2):
        raise ValueError(f"FLAC header mismatch in {directory}")
    (directory / "score.abc").write_text(row["stripped_abc"])
    duration = len(audio)/48000
    meta = dict(**fields(p), side=side, rendered=True, tier=row["tier"],
                request=sem.plan.request.to_dict(), request_identity=value.ar.request_identity,
                T_abc=row["T_abc"], T_semantic=frames/25, T_audio=duration,
                abs_error_audio_s=abs(duration-p["target_s"]),
                stage2_drift_s=abs(duration-row["T_abc"]), sample_rate=48000, channels=2,
                frames=len(audio), semantic_tokens=frames, semantic_truncated=sem.truncated,
                semantic_timing=sem.timing, nar_batch=value.batch_size, nar_s=value.seconds,
                decode_s=seconds, path=str(directory.relative_to(OUT)))
    write(directory / "meta.json", meta)
    meta.pop("request")
    return meta


def stage_c(prompts, b, status):
    status.begin("C", "clean pipeline", 0)
    release()
    best = b["best_controlled_tier"]
    sides = {"t0": "T0", "controlled": best}
    c = dict(best_controlled_tier=best, renders=[], summary={})
    jobs = []
    for i, p in enumerate(prompts):
        if not p["render_audio"]:
            continue
        for side, tier in sides.items():
            row = b["tiers"][tier][i]
            assert row["id"] == p["id"]
            if not row["abc_valid"] or not row.get("stripped_abc"):
                skip = dict(**fields(p), side=side, tier=tier, rendered=False,
                            reason=row.get("error", "missing ABC"))
                c["renders"].append(skip)
                status.audio += p["target_s"]
                status.decoded += p["target_s"]
                print("Skipping", side, p["id"], skip["reason"], flush=True)
                continue
            jobs.append((p, dict(row, tier=tier), side))
    write(C_FILE, c)
    with dp.clean_pipeline() as pipe:
        for batch, ars in semantic_batches(pipe, jobs, status):
            for j, value in nar_batches(pipe, ars, status):
                p, row, side = batch[j]
                meta = render(pipe, p, row, side, value, status)
                c["renders"].append(meta)
                status.decoded += p["target_s"]
                write(C_FILE, c)
                status.done(audio_completed=len(c["renders"]), last_render=meta["path"])
    assert len(c["renders"]) == 24
    for side in sides:
        c["summary"][side] = splits([r for r in c["renders"] if r["side"] == side], audio=True)
    c["complete_pairs"] = sum(
        sum(r["rendered"] for r in c["renders"] if r["id"] == p["id"]) == 2
        for p in prompts if p["render_audio"])
    write(C_FILE, c)
    status.done(complete_pairs=c["complete_pairs"])
    return c


def run(status, resume=False):
    import torch
    from yue2.tokenization_yue2 import YuE2TextTokenizer

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected the assigned single BF16 CUDA device")
    torch.cuda.set_per_process_memory_fraction(27 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prompts = json.loads(dp.PROMPTS.read_text())
    tok = YuE2TextTokenizer(dp.MODEL / "qwen.tiktoken")
    git = subprocess.check_output(["git", "-C", dp.REPO, "rev-parse", "HEAD"], text=True).strip()
    status.update(git_commit=git)
    if resume and A_FILE.exists():
        a = json.loads(A_FILE.read_text())
        assert a.get("best_inference_epoch") in EPOCHS and all(
            len(a.get("epochs", {}).get(ep, [])) == len(prompts) for ep in EPOCHS
        )
        status.data["warnings"] = list(a.get("warnings", []))
        status.symbolic += 3 * sum(p["target_s"] for p in prompts)
        status.done(resumed_stage_a=True, best_inference_epoch=a["best_inference_epoch"])
    else:
        a = stage_a(tok, prompts, status)
    if resume and B_FILE.exists():
        status.symbolic += 2 * sum(p["target_s"] for p in prompts)
    b = stage_b(tok, prompts, a, status, resume=resume)
    c = stage_c(prompts, b, status)
    status.begin("D", "aggregate", 0)
    results = dict(status="ok", started_utc=status.data["started_utc"], completed_utc=utc(),
                   git_commit=git, model=str(dp.MODEL), vae=str(dp.VAE), prompts=prompts,
                   best_inference_epoch=a["best_inference_epoch"],
                   best_controlled_tier=b["best_controlled_tier"],
                   warnings=status.data["warnings"], fallbacks=status.data["fallbacks"],
                   stage_a=a, stage_b=b, stage_c=c)
    write(OUT / "eval_results.json", results)
    status.update(status="ok", state="ok", stage="complete", operation="complete")


if __name__ == "__main__":
    import sys
    os.umask(0o077)
    resume = "--resume" in sys.argv[1:]
    if not resume and (OUT / "eval_status.json").exists():
        raise FileExistsError("An evaluation already owns results_v1")
    progress = Progress()
    try:
        run(progress, resume=resume)
    except BaseException as error:
        traceback.print_exc()
        progress.update(state="failed", status="failed", error=repr(error))
        raise
