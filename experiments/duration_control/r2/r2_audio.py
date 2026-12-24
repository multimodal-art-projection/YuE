"""Frozen base semantic/NAR/decoder path and separate symmetric semantic-only T4."""
import time

from r2_common import OUT, Progress, save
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
    return dict(**metadata(row), rendered=True, truncated=False,
                T_audio=len(audio)/48000, semantic_frames=frames, path=str(path.relative_to(OUT)),
                sample_rate=48000, channels=2, nar_batch=value.batch_size)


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
                record(dict(**metadata(row), rendered=False, error=str(value)[:500]))
            else:
                try:
                    result = render(pipe, row, value)
                except ValueError as exc:
                    result = dict(**metadata(row), rendered=False, error=str(exc)[:500])
                record(result)
        pos += len(chunk)
        del results


def evaluate(pipe, jobs):
    from yue2.pipeline import ARResult, SemanticResult
    from yue2.protocol import CODEC_OFFSET
    from yue2.storage import identity
    sampling = pipe.generation_config.semantic
    normal, screened = [], []
    # Produce requests exactly once. Both paths share score, prompt, base weights and seed.
    progress = Progress("eval_audio", len(jobs), "renders")
    valid = []
    for p, row in jobs:
        if not row["abc_valid"]:
            miss = dict(**metadata(row), error=row.get("error", "invalid plan"),
                        truncated=row["truncated"])
            normal.append(dict(**miss, rendered=False))
            if row["arm"] != "T0":
                screened.append(dict(**miss, screened=False))
            continue
        assert "% [left:" not in row["stripped_abc"]
        request = dp.SongRequest(style=p["style"], lyrics=p["lyrics"], id=p["id"],
                                 seed=p["seed"], abc=row["stripped_abc"])
        valid.append((row, pipe.plan(request=request)))
    model = pipe._load_model()

    def record(row):
        normal.append(row)
        save(OUT/"renders.json", normal)
        progress.update(len(normal), rendered=sum(x["rendered"] for x in normal))

    cursor = 0
    while cursor < len(valid):
        batch = valid[cursor:cursor+8]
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
                record(dict(**metadata(row), rendered=False, truncated=truncated,
                            error="semantic token limit" if truncated else "empty semantic output"))
                continue
            sem = SemanticResult(plan, [t-CODEC_OFFSET for t in ids], timing, truncated)
            config = pipe.effective_config(plan.request)
            uid = identity(dict(request=plan.request.to_dict(), config=config, weights=pipe.weights))
            tasks.append((row, ARResult(sem, config, uid, started)))
        decode(pipe, tasks, progress, record)
        cursor += n
    save(OUT/"renders.json", normal)
    assert len(normal) == 36
    progress = Progress("eval_T4", 24, "screens")
    jobs4 = [(r, plan) for r, plan in valid if r["arm"] != "T0"]
    cursor = 0
    while cursor < len(jobs4):
        batch = jobs4[cursor:cursor+8]
        prefixes = [plan.prefix for _, plan in batch]
        limit = 1 + max(frame_limits(row["T_abc"])[1] for row, _ in batch)
        n, _ = dp.admit(model, prefixes, limit)
        rows = [row for row, _ in batch[:n]]
        progress.update(len(screened), operation="semantic_T4", batch_size=n)
        result = guarded_rows(model, rows, prefixes[:n], "t4", limit, progress, sampling)
        for row, screen in zip(rows, result, strict=True):
            screened.append(dict(**metadata(row), **screen))
        save(OUT/"t4.json", screened)
        cursor += n
        progress.update(len(screened))
    assert len(screened) == 24
    return normal, screened
