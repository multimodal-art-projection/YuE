"""Deterministic pure-QQ split. Consume only Phase 2A's accepted real-song records."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from align_lrc_abc import BUDGET, COUNT, DURATION, SongRequest, strip_labels
from select_qq import BUCKETS, SEED, bucket
from watch_plan import publish, utc

BINS = [*BUCKETS, ">=300s"]
EXPECTED = dict(zip(BINS, [19, 66, 136, 301, 340, 506, 575, 658, 9], strict=True))
WEIGHTS = dict(zip(BINS, [6, 3, 2, 1, 1, 1, 1, 1, 1], strict=True))
# Quotas reserve five of the nine longest songs and give an integral 15% replay.
QUOTAS = {"val": [2, 6, 14, 25, 25, 25, 25, 25, 2], "test": [2, 7, 14, 25, 25, 25, 25, 25, 2]}
DATA = Path("/workspace/yue2-exp/data_prep/dataset_qq_v1")


def vanilla_pair(row):
    prompt, abc = strip_labels(row["prompt"], row["abc"])
    _, marker, lyrics = prompt.partition("\n[Lyrics]\n")
    assert marker and lyrics.endswith("\n")
    assert prompt == SongRequest(style=row["tags"], lyrics=lyrics[:-1]).text()
    assert prompt != row["prompt"] and abc != row["abc"]
    assert not (BUDGET.search(abc) or COUNT.search(abc) or DURATION.search(prompt))
    return prompt, abc


def read_qq(folder):
    rows, invalid = [], Counter()
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_bytes())
        if not row["valid"]:
            invalid[row["reason"]] += 1
            continue
        assert row["source"] == "qq" and not row["vanilla"]
        row["bucket"] = ">=300s" if row["target_s"] >= 300 else bucket(row["target_s"])
        rows.append(row)
    hist = Counter(r["bucket"] for r in rows)
    assert hist == EXPECTED, hist
    assert len({r["id"] for r in rows}) == len(rows) == 2610
    return rows, invalid


def groups(rows):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    known, unknown = defaultdict(list), []
    for row in rows:
        ids = row.get("singer_ids") or []
        for other in ids[1:]:
            parent[find(other)] = find(ids[0])
    for row in rows:
        if row.get("singer_ids"):
            known[find(row["singer_ids"][0])].append(row)
        else:
            unknown.append(row)
    return list(known.values()), unknown


def choose(rows, rng):
    components, unknown = groups(rows)
    rng.shuffle(components)
    hists = [Counter(r["bucket"] for r in group) for group in components]
    left = {k: Counter(dict(zip(BINS, v, strict=True))) for k, v in QUOTAS.items()}
    owners = {}
    # Fill scarce buckets first, alternating holdouts. Whole components must fit.
    for b in sorted(BINS, key=EXPECTED.get):
        while any(c[b] for c in left.values()):
            for name, need in left.items():
                if not need[b]:
                    continue
                candidates = (
                    i for i, h in enumerate(hists) if i not in owners and h[b] and h <= need
                )
                i = next(candidates, None)
                if i is None:
                    raise ValueError(f"Unreachable quota for {name}, {b}, remaining {need}")
                owners[i] = name
                need.subtract(hists[i])
    splits = {"train_unique": list(unknown), "val": [], "test": []}
    for i, group in enumerate(components):
        splits[owners.get(i, "train_unique")].extend(group)
    singers = {}
    for name, split in splits.items():
        rng.shuffle(split)
        for r in split:
            assert r.get("singer_ids") or name == "train_unique"
            for sid in r.get("singer_ids") or []:
                assert singers.setdefault(sid, name) == name
    assert sum(map(len, splits.values())) == len(rows)
    return splits, {
        "components": len(components),
        "missing_singer_train": len(unknown),
        "unique_singers": len(singers),
        "singer_overlap": 0,
        "zero_leakage": True,
    }


def balance(unique, rng):
    train = [r.copy() for r in unique for _ in range(WEIGHTS[r["bucket"]])]
    assert len(train) * 15 % 100 == 0
    eligible = [r for r in train if r["bucket"] in BINS[3:8]]
    for r in rng.sample(eligible, len(train) * 15 // 100):
        r["prompt"], r["abc"] = vanilla_pair(r)
        r["vanilla"] = True
    rng.shuffle(train)
    assert all(
        not r["vanilla"] and DURATION.search(r["prompt"]) for r in train if r["target_s"] < 120
    )
    return train


def build(out):
    rng = random.Random(SEED)
    rows, rejected = read_qq(out.parent / "qq")
    sets, audit = choose(rows, rng)
    sets["train"] = balance(sets["train_unique"], rng)
    summary = dict(
        path=str(out),
        created_utc=utc(),
        seed=SEED,
        source="qq",
        valid=len(rows),
        bucket_field="target_s",
        invalid_by_reason=rejected,
        input_buckets=EXPECTED,
        upsampling=WEIGHTS,
        splits={},
        **audit,
    )
    tmp = out.with_suffix(".building")
    if out.exists():
        raise FileExistsError(out)
    tmp.mkdir()
    for name, split in sets.items():
        vanilla = Counter(r["bucket"] for r in split if r["vanilla"])
        hist = Counter(r["bucket"] for r in split)
        summary["splits"][name] = {
            "n": len(split),
            "buckets": {b: hist[b] for b in BINS},
            "vanilla": sum(vanilla.values()),
            "vanilla_buckets": vanilla,
        }
        with (tmp / (name + ".jsonl")).open("x") as f:
            for r in split:
                print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
    summary["vanilla_replay"] = summary["splits"]["train"]["vanilla"]
    publish(tmp / "summary.json", summary)
    tmp.rename(out)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    build(parser.parse_args().out)
