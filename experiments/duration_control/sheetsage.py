"""Single-window (<300 s) SheetSage2, with per-song generation stops."""

import importlib
import json
import sys
import time

from stream_qq import AUDIO, ROOT, save

OUTPUT = ROOT / "sheet"
PILOT = ROOT / "pilot"


def read(p):
    return json.loads(p.read_text())


def load():
    import torch
    from transformers import AutoModel

    assert torch.cuda.is_available()
    model = (
        AutoModel.from_pretrained("m-a-p/SheetSage2", trust_remote_code=True, local_files_only=True)
        .eval()
        .cuda()
    )
    pkg = type(model).__module__.rsplit(".", 1)[0]

    def module(name):
        return importlib.import_module(pkg + "." + name + "_sheetsage2")

    model.g = module("generation")
    model.audio_module = module("audio")
    model.exporter = module("exports")
    model.prompts = model.tokenizer.normalize_prompts(model.g.FULL_TASK_PROMPTS)
    return model


def song(model, meta):
    x = model.audio_module.load_audio(AUDIO / (meta["id"] + ".flac"))
    duration = len(x) / 24000
    if abs(duration - meta["seconds"]) > 1 / 24000 + 1e-6 or duration > 300:
        raise ValueError("unexpected transcode length " + meta["id"])
    return model.audio_module.slice_audio(x, 0, model.hparams.input_audio_length), duration


def record(meta, duration, out, n_tokens, warnings):
    lab = out["labs"]
    row = dict(
        id=meta["id"],
        duration=duration,
        abc=out["abc"],
        warnings=warnings,
        tokens=n_tokens,
        abc_error=out["abc_error"],
        labs={k: lab[k] for k in ("structure", "beat", "key", "downbeat") if k in lab},
        events=len(out["events"]),
        formats=sorted(out),
    )
    save(OUTPUT / (meta["id"] + ".json"), row)
    print("transcribed", meta["id"], round(duration, 2), n_tokens, len(row["abc"] or ""), flush=True)
    return row


def native_one(model, meta):
    import torch

    with torch.inference_mode():
        out = model.transcribe(str(AUDIO / (meta["id"] + ".flac")))
        return record(meta, out["duration_seconds"], out, len(out["tokens"][0]), out["warnings"])


def export_one(model, meta, duration, tokens):
    import torch

    g = model.g
    decoded, warning = g.decode_generated_tokens(model.tokenizer, torch.tensor(tokens), meta["id"], 0)
    lookup = g.event_time_map(decoded, model.hparams.input_audio_length)
    events = g.stitched_window_events(decoded, lookup, 0.0, 0.0, duration, duration, 0)
    events.sort(key=lambda e: (e["time"], e["global_subbeat"]))
    stitched = dict(
        schema_version=model.tokenizer.schema_version,
        prompts=list(model.prompts),
        events=events,
        has_eos=True,
    )
    result = model.exporter.export_result(
        stitched, model.tokenizer, None, duration, paper=False, melody_only=False
    )
    payload = result.pop("payload")
    return record(
        meta, duration, {**result, **payload}, len(tokens), [warning["error"]] if warning else []
    )


def measure(name, fn):
    import torch

    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    rows = fn()
    torch.cuda.synchronize()
    end = time.time()
    m = dict(
        start=t,
        end=end,
        wall=end - t,
        ids=[r["id"] for r in rows],
        songs_per_min=60 * len(rows) / (end - t),
        peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    save(PILOT / (name + ".json"), m)
    print(m, flush=True)


def choose():
    metas = sorted((read(p) for p in AUDIO.glob("*.meta.json")), key=lambda m: m["id"])
    groups = [
        [m for m in metas if a <= m["seconds"] < b] for a, b in ((30, 90), (120, 180), (210, 270))
    ]
    print("available per duration", list(map(len, groups)), flush=True)
    if not all(groups) or sum(map(len, groups)) < 10:
        raise ValueError("pilot needs more candidates")
    chosen = [next(m for m in groups[1] if m["id"] == "5085341")]
    groups[1].remove(chosen[0])
    for i in range(9):
        group = groups[i % 3] or max(groups, key=len)
        chosen.append(group.pop(0))
    save(PILOT / "selection.json", [m["id"] for m in chosen])


def main():
    OUTPUT.mkdir(exist_ok=True)
    PILOT.mkdir(exist_ok=True)
    if sys.argv[1] == "one":
        metas = [read(AUDIO / "5085341.meta.json")]
    else:
        if not (PILOT / "selection.json").exists():
            choose()
        metas = [read(AUDIO / (sid + ".meta.json")) for sid in read(PILOT / "selection.json")]
    model = load()
    print("SheetSage2 ready", time.time(), flush=True)
    if sys.argv[1] == "one":
        measure("one", lambda: [native_one(model, metas[0])])
    else:
        from batch_sheet import transcribe

        measure("batch", lambda: transcribe(model, metas[1:]))


if __name__ == "__main__":
    main()
