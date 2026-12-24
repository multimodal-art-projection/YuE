"""Summarize measured intervals and publish reusable pilot rows."""

import json
import statistics as st
import sys
from collections import Counter

from align_lrc_abc import hindsight, qq
from gen_hindsight_plans import RAW, B
from select_qq import bucket
from sheetsage import AUDIO, OUTPUT, PILOT, ROOT, read, save


def gpu(timings):
    samples = [
        s
        for line in (ROOT / "gpu.jsonl").read_text().splitlines()
        if any(m["start"] <= (s := json.loads(line))["t"] <= m["end"] for m in timings)
    ]
    n = sum(len(m["ids"]) for m in timings)
    return dict(
        n_songs=n,
        songs_per_min=round(60 * n / sum(m["wall"] for m in timings), 3),
        gpu_util_pct=round(st.mean(s["util"] for s in samples), 2),
        peak_vram_gib=round(max(s["used"] for s in samples) / 2**30, 3),
        peak_allocated_gib=round(max(m["peak_alloc_gib"] for m in timings), 3),
    )


def sheet_report():
    a = ROOT / "qq"
    a.mkdir(exist_ok=True)
    times = [read(PILOT / (n + ".json")) for n in ["one", "batch"]]
    rows = []
    for sid in read(PILOT / "selection.json"):
        result = read(OUTPUT / (sid + ".json"))
        row = qq(read(AUDIO / (sid + ".meta.json")), result)
        save(a / (sid + ".json"), row)
        print(
            sid,
            round(row["audio_seconds"], 3),
            row.get("seconds"),
            row.get("abs_err_pct"),
            row.get("reason"),
            row.get("detail", ""),
            row.get("unmapped_lines"),
        )
        rows.append(row)
    errs = [r["abs_err_pct"] for r in rows if "abs_err_pct" in r]
    metrics = dict(
        **gpu(times),
        abc_valid_count=len(errs),
        abc_valid_rate=len(errs) / len(rows),
        valid_within_8pct=sum(x["valid"] for x in rows),
        mean_abs_err_pct=st.mean(errs),
        median_abs_err_pct=st.median(errs),
        single=gpu(times[:1]),
        batch9=gpu(times[1:]),
        durations=[
            {k: r.get(k) for k in ("id", "audio_seconds", "seconds", "abs_err_pct", "valid", "reason")}
            for r in rows
        ],
        formats=read(OUTPUT / (rows[0]["id"] + ".json"))["formats"],
        venv_used=sys.executable,
        normalization="Native ABC verbatim, no change to unit, key, meter, Z rests or voice names. LAB structure times in seconds. BPM, initial key and meter from ABC.",
        roundtrip_count=len(errs),
        unmapped_lrc_lines=sum(r.get("unmapped_lines", 0) for r in rows),
    )
    print({k: v for k, v in metrics.items() if k not in ("durations", "formats")})
    save(PILOT / "sheet_report.json", metrics)
    for row in [r for r in rows if r["valid"]][:2]:
        print(
            row["prompt"].split("[Lyrics]")[0] + "[Lyrics]",
            [line for line in row["prompt"].split("[Lyrics]")[1].splitlines() if line.startswith("[")][
                :6
            ],
        )
        print("\n".join(row["abc"].splitlines()[:10]))


def plan_report():
    t = read(PILOT / "hindsight_time.json")
    rows = []
    for i in range(t["n"]):
        name = f"plan_{i:05}.json"
        row = hindsight(read(RAW / name))
        save(B / name, row)
        if not row["valid"]:
            print(name, row["reason"], row.get("detail", "")[:120])
        rows.append(row)
    seconds = [r["seconds"] for r in rows if r["valid"]]
    report = dict(
        n_songs=len(rows),
        engine="vllm",
        version="0.19.0",
        concurrency=20,
        songs_per_min=60 * len(rows) / (t["end"] - t["start"]),
        load_s=t["load_s"],
        abc_valid_count=len(seconds),
        abc_valid_rate=len(seconds) / len(rows),
        range_s=[min(seconds), max(seconds)] if seconds else None,
        buckets=Counter(map(bucket, seconds)),
        seconds=seconds,
        rejected=Counter(r["reason"] for r in rows if not r["valid"]),
    )
    save(PILOT / "plan_report.json", report)
    print(report)


if __name__ == "__main__":
    (sheet_report if sys.argv[1] == "sheet" else plan_report)()
