"""Disjoint connected components of all singer IDs, or synthetic request template."""

import json
import random
import statistics
from collections import Counter, defaultdict

from align_lrc_abc import SCHEMA, strip_labels
from select_qq import BUCKETS, SEED, bucket
from stream_qq import PARTS, ROOT, save
from watch_gpu import utc


def identities(r):
    if r["source"] == "qq":
        return ["artist/" + sid for sid in (r["singer_ids"] or ["unknown"])]
    return ["request/" + r["template"]]


def split(rows):
    rng = random.Random(SEED)
    parent = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for row in rows:
        members = identities(row)
        for x in members[1:]:
            parent[find(x)] = find(members[0])
    groups = defaultdict(list)
    for row in rows:
        row["bucket"] = bucket(row["seconds"])
        groups[find(identities(row)[0])].append(row)
    available = list(groups)
    rng.shuffle(available)
    hists = {k: Counter(r["bucket"] for r in groups[k]) for k in available}
    sets = dict(train=[], val=[], test=[])
    counts = {name: Counter() for name in sets}
    # Alternate holdouts, giving missing duration bins first priority. Reserve large
    # components and unidentified singers for training. Never cut a component.
    target = min(200, len(rows) // 5)
    share = sum(r["source"] == "hindsight" for r in rows) / len(rows)
    for _ in range(target):
        changed = False
        for name in ("val", "test"):
            left = target - len(sets[name])
            if not left:
                continue
            hist = counts[name]

            def priority(k):
                bins = hists[k]
                coverage = sum(not hist[b] for b in bins if b in BUCKETS)
                fill = sum(
                    min(n, max(0, target / 8 - hist[b])) for b, n in bins.items() if b in BUCKETS
                )
                b_count = hist["hindsight"]
                after = b_count + (len(groups[k]) if k.startswith("request/") else 0)
                balance = abs(target * share - b_count) - abs(target * share - after)
                return (coverage, fill + balance, len(groups[k]))

            best = max(
                (k for k in available if len(groups[k]) <= left and k != "artist/unknown"),
                key=priority,
                default=None,
            )
            if best is None:
                continue
            sets[name].extend(groups[best])
            hist.update(hists[best])
            hist.update(r["source"] for r in groups[best])
            available.remove(best)
            changed = True
        if not changed:
            break
    for k in available:
        sets["train"].extend(groups[k])
    seen = {}
    for name, records in sets.items():
        rng.shuffle(records)
        for row in records:
            for identity in identities(row):
                assert seen.setdefault(identity, name) == name
    assert sum(map(len, sets.values())) == len(rows)
    for row in rng.sample(sets["train"], round(0.15 * len(sets["train"]))):
        row["prompt"], row["abc"] = strip_labels(row["prompt"], row["abc"])
        row["vanilla"] = True
    return sets


def summary(rows):
    return dict(
        n=len(rows),
        vanilla=sum(r["vanilla"] for r in rows),
        buckets=Counter(r["bucket"] for r in rows),
        sources=Counter(r["source"] for r in rows),
        source_buckets={
            s: Counter(r["bucket"] for r in rows if r["source"] == s) for s in ["qq", "hindsight"]
        },
    )


def merge():
    out = ROOT / "dataset"
    out.mkdir(exist_ok=True)
    rows = []
    rejects = Counter()
    audio_errors = []
    for source in ["qq", "hindsight"]:
        for path in sorted((ROOT / source).glob("*.json")):
            r = json.loads(path.read_text())
            if "abs_err_pct" in r:
                audio_errors.append(r["abs_err_pct"])
            if r["valid"]:
                rows.append(r)
            else:
                rejects[source + "." + r["reason"]] += 1
    extracted = Counter()
    for part in PARTS.glob("*.json"):
        extracted.update(json.loads(part.read_text())["counts"])
    assert len(list(PARTS.glob("*.json"))) == 24
    assert extracted["accepted"] == sum(r["source"] == "qq" for r in rows) + sum(
        n for k, n in rejects.items() if k.startswith("qq.")
    )
    assert sum(r["source"] == "hindsight" for r in rows) >= 1500
    sets = split(rows)
    info = dict(
        completed_utc=utc(),
        seed=SEED,
        prompt_abc_schema=SCHEMA,
        extraction=extracted,
        errors=rejects,
        qq_parsed_mean_abs_err_pct=statistics.mean(audio_errors),
        qq_parsed_median_abs_err_pct=statistics.median(audio_errors),
        all_rows=summary(rows),
        splits={},
        singer_and_template_leakage=0,
    )
    for name, data in sets.items():
        info["splits"][name] = summary(data)
        temp = out / (name + ".partial")
        with temp.open("w") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(out / (name + ".jsonl"))
    info["missing_buckets"] = {
        name: sorted(set(BUCKETS) - set(x["buckets"])) for name, x in info["splits"].items()
    }
    info["qq_target_reached"] = info["all_rows"]["sources"]["qq"] >= 3000
    save(ROOT / "DONE.json", info)
    return info
