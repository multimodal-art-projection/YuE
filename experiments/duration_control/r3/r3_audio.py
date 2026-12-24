"""Frozen base semantic/NAR/decoder path and separate symmetric semantic-only T4."""
import time

from r3_common import OUT, PROMPTS, R2, Progress, read, save
from r3_eval import T3, report
from r2_decode import frame_limits, guarded_rows
import duration_planner as dp


def metadata(row):
    return {k: row.get(k) for k in ("id", "arm", "target_s", "T_abc", "abc_valid", "group", "seed")}


def render(pipe, row, value):
    import numpy as np
    import soundfile as sf
    frames = len(value.ar.semantic.tokens)
    audio = pipe.decode(value.latents)
    if (len(value.latents) != frames or audio.shape != (frames*1920-64, 2)
            or not np.isfinite(audio).all()):
        raise ValueError(f"invalid 48 kHz stereo shape/values {audio.shape}, {frames} tokens")
    folder = OUT / "audio" / row["arm"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (row["id"]+".flac")
    tmp = path.with_suffix(".partial")
    sf.write(tmp, audio, 48000, format="FLAC", subtype="PCM_24")
    info = sf.info(tmp)
    if (info.frames, info.samplerate, info.channels) != (len(audio), 48000, 2):
        raise ValueError("FLAC header mismatch")
    tmp.rename(path)
    return {**metadata(row), "rendered": True, "truncated": False, "T_audio": len(audio)/48000,
            "semantic_frames": frames, "path": str(path.relative_to(OUT)), "sample_rate": 48000,
            "channels": 2, "nar_batch": value.batch_size}


def decode(pipe, tasks, progress, record):
    from yue2.pipeline import NARResult
    pos = 0
    while pos < len(tasks):
        chunk = tasks[pos:]
        while len(chunk) > 1 and not pipe.nar_batch_admission([ar for _, ar in chunk])["allowed"]:
            chunk = chunk[:-1]
        progress.update(operation="NAR", batch_size=len(chunk))
        if len(chunk) == 1:
            ar = chunk[0][1]
            started = time.monotonic()
            latents = pipe.synthesize(ar.semantic)
            results = [NARResult(ar, latents, time.monotonic()-started, 1)]
        else:
            results = pipe.generate_nar_batch([ar for _, ar in chunk])
        for (row, _), value in zip(chunk, results, strict=True):
            progress.update(operation="decode", item=row["id"], arm=row["arm"])
            if isinstance(value, Exception):
                record({**metadata(row), "rendered": False, "error": str(value)[:500]})
            else:
                try:
                    result = render(pipe, row, value)
                except (OSError, ValueError) as exc:
                    result = {**metadata(row), "rendered": False, "error": str(exc)[:500]}
                record(result)
        pos += len(chunk)
        del results


def evaluate(pipe, jobs):
    from yue2.pipeline import ARResult, SemanticResult
    from yue2.protocol import CODEC_OFFSET
    from yue2.storage import identity
    sampling = pipe.generation_config.semantic
    prior = read(OUT/"renders.json") if (OUT/"renders.json").exists() else []
    normal = [r for r in prior if r.get("rendered") and (OUT/r["path"]).is_file()
              and (OUT/r["path"]).stat().st_size]
    rendered_ids = {r["id"] for r in normal}
    screened = read(OUT/"t4.json") if (OUT/"t4.json").exists() else []
    screened = [r for r in screened if r.get("screened")]
    screened_ids = {r["id"] for r in screened}
    # Produce requests exactly once. Both paths share score, prompt, base weights and seed.
    progress = Progress("audio", 2*len(jobs), "renders")
    valid = []
    for p, row in jobs:
        if not row["abc_valid"] or row["truncated"]:
            miss = {**metadata(row), "error": row.get("error", "invalid plan"),
                    "truncated": row["truncated"]}
            normal.append({**miss, "rendered": False})
            screened.append({**miss, "screened": False})
            continue
        assert all(x not in row["stripped_abc"] for x in ("% [left=", "% [budget:"))
        request = dp.SongRequest(style=p["style"], lyrics=p["lyrics"], id=p["id"],
                                 seed=p["seed"], abc=row["stripped_abc"])
        try:
            valid.append((row, pipe.plan(request=request)))
        except ValueError as exc:
            miss = {**metadata(row), "error": str(exc)[:500]}
            normal.append({**miss, "rendered": False})
            screened.append({**miss, "screened": False})
    model = pipe._load_model()

    def record(row):
        normal.append(row)
        save(OUT/"renders.json", normal)
        progress.update(len(normal), rendered=sum(x["rendered"] for x in normal))

    cursor = 0
    needed = [(r, plan) for r, plan in valid if r["id"] not in rendered_ids]
    while cursor < len(needed):
        batch = needed[cursor:cursor+8]
        prefixes = [plan.prefix for _, plan in batch]
        n, _ = dp.admit(model, prefixes, sampling.max_tokens)
        batch = batch[:n]
        progress.update(len(normal), operation="semantic", batch_size=n)
        started = time.perf_counter()
        raw = dp.native_rows(model, prefixes[:n], sampling, [p.request.seed for _, p in batch],
                             "semantic", progress.tick)
        tasks = []
        for (row, plan), (ids, timing, truncated) in zip(batch, raw, strict=True):
            if not ids or truncated:
                record({**metadata(row), "rendered": False, "truncated": truncated,
                        "error": "semantic token limit" if truncated else "empty semantic output"})
                continue
            sem = SemanticResult(plan, [t-CODEC_OFFSET for t in ids], timing, truncated)
            config = pipe.effective_config(plan.request)
            uid = identity(dict(request=plan.request.to_dict(), config=config, weights=pipe.weights))
            tasks.append((row, ARResult(sem, config, uid, started)))
        decode(pipe, tasks, progress, record)
        cursor += n
    save(OUT/"renders.json", normal)
    assert len(normal) == 12
    progress.update(12, operation="semantic_T4")
    jobs4 = [(r, plan) for r, plan in valid if r["id"] not in screened_ids]
    cursor = 0
    while cursor < len(jobs4):
        batch = jobs4[cursor:cursor+8]
        prefixes = [plan.prefix for _, plan in batch]
        limit = 1 + max(frame_limits(row["T_abc"])[1] for row, _ in batch)
        n, _ = dp.admit(model, prefixes, limit)
        rows = [row for row, _ in batch[:n]]
        progress.update(12+len(screened), operation="semantic_T4", batch_size=n)
        result = guarded_rows(model, rows, prefixes[:n], "t4", limit, progress, sampling)
        for row, screen in zip(rows, result, strict=True):
            screened.append({**metadata(row), **screen})
        save(OUT/"t4.json", screened)
        cursor += n
        progress.update(12+len(screened))
    save(OUT/"t4.json", screened)
    assert len(screened) == 12
    return normal, screened


def run():
    old = read(R2/"eval_results.json")["audio"]
    expected = [r["id"] for r in old if r["arm"] == "R2-LoRA-T3"]
    panel = {p["id"]: p for p in read(PROMPTS) if p["render_audio"] and not p["is_pair"]}
    assert len(expected) == len(panel) == 12 and set(expected) == set(panel)
    generated = {r["id"]: r for r in read(OUT/(T3+".json"))}
    jobs = [(panel[i], generated[i]) for i in expected]
    jobs.sort(key=lambda x: x[1].get("T_abc", float("inf")))
    with dp.clean_pipeline() as pipe:
        renders, screens = evaluate(pipe, jobs)
    assert {r["id"] for r in renders} == {r["id"] for r in screens} == set(expected)
    report(renders, screens)


if __name__ == "__main__":
    run()
