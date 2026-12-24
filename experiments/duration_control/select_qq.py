"""Build the Phase 2A manifest on intern from the two published row inventories."""

import collections
import concurrent.futures
import json
import random
import sys
from pathlib import Path

ROOT = Path("/mnt/s3/noiz-storage/data/pengjun/vae/music_batch2/analysis")
EDGES = (30, 60, 90, 120, 150, 180, 210, 240, 300)
BUCKETS = [f"{a}-{b}s" for a, b in zip(EDGES, EDGES[1:])]
SEED = 20261224


def bucket(seconds):
    return next(
        (label for a, b, label in zip(EDGES, EDGES[1:], BUCKETS) if a <= seconds < b),
        "<30s" if seconds < 30 else "300s+",
    )


def inventory(i):
    prefix = "duration-spectrum-20261102" if i <= 38 else "increment-039-076-20261107"
    part = f"{i:03}"
    counts, rows, n = collections.Counter(), [], 0
    with (ROOT / prefix / "parts" / part / "rows.jsonl").open("rb") as f:
        for line in f:
            r = json.loads(line)
            n += 1
            b = bucket(r["seconds"])
            counts[b] += 1
            if i <= 24 and b in BUCKETS:
                assert r["archive"] == f"qq_singing_80k_part_{part}_of_080.tar.zst"
                assert Path(r["file"]).stem == str(r["id"]) and str(r["id"]).isdigit()
                pref = r["sample_rate"] in (44100, 48000) and r["channels"] == 2
                rows.append(
                    (
                        pref,
                        dict(
                            archive=r["archive"],
                            part=part,
                            id=str(r["id"]),
                            file=r["file"],
                            seconds=r["seconds"],
                            bucket=b,
                        ),
                    )
                )
    return n, counts, rows


def main(out):
    groups = {b: [[], []] for b in BUCKETS}
    totals = collections.Counter()
    n = 0
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for count, hist, rows in pool.map(inventory, range(1, 77)):
            totals.update(hist)
            n += count
            for pref, r in rows:
                groups[r["bucket"]][int(not pref)].append(r)
    rng = random.Random(SEED)
    summary, selected = {}, []
    for b, (first, second) in groups.items():
        quota = len(first) + len(second) if b in BUCKETS[:2] else 800
        chosen = []
        for entries in (first, second):
            k = min(len(entries), quota - len(chosen))
            chosen.extend(entries if len(entries) == k else rng.sample(entries, k))
        summary[b] = dict(
            all_76=totals[b],
            available_24=len(first) + len(second),
            preferred_24=len(first),
            selected=len(chosen),
        )
        selected.extend(chosen)
    selected.sort(key=lambda r: (r["part"], r["file"]))
    assert len(set(r["id"] for r in selected)) == len(selected)
    result = dict(
        seed=SEED,
        rows_read=n,
        parts=[f"{i:03}" for i in range(1, 25)],
        bucket_summary=summary,
        total_selected=len(selected),
    )
    print(json.dumps(result))
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(**result, items=selected), ensure_ascii=False) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
