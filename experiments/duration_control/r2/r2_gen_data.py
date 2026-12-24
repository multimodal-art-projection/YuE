"""Two native pools, source-linked alternatives, disjoint grouped splits and replay."""
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, wait
from itertools import count

from r2_common import (BUCKETS, CHECKS, DATA, OUT, PROMPTS, SEED, Progress, append,
                       read, save, utc)
from r2_filters import rejection
from r2_prompts import key, qq

TARGET = {1: 380, 2: 260}


def exclusions():
    panel = read(PROMPTS)
    ids = {x[k] for x in panel for k in ("source_id", "id")}
    lyrics = {key(x["lyrics"]) for x in panel}
    artists = {a for split in ("val", "test") for r in qq(split) for a in r["artists"]}
    return ids, lyrics, artists


def candidates():
    from r2_native import rich
    blocked, seen, artists = exclusions()
    rng = random.Random(SEED)
    source = list(qq("train"))
    rng.shuffle(source)
    for item in read(CHECKS / "smoke_songs.json"):
        seen.add(key(item["lyrics"]))
        blocked.add(item["id"])
    real = iter(source)
    generated = count()
    for i in count():
        while True:
            if i % 2:
                p = rich(next(generated))
            else:
                p = next(real, None)
                if p is None:
                    raise RuntimeError("exhausted distinct QQ requests")
                p.update(id="qq-"+p["source_id"], seed=SEED+10000+i)
                if artists.intersection(p["artists"]) or not p["artists"]:
                    continue
            text = key(p["lyrics"])
            if text and text not in seen and p["source_id"] not in blocked and p["id"] not in blocked:
                blocked.add(p["id"])
                seen.add(text)
                yield p
                break


class Pool:
    def __init__(self, number):
        self.number = number
        self.limit = TARGET[number]
        self.wall_start = time.time()
        self.progress = Progress(f"pool{number}", self.limit, "accepted_songs")
        self.accepted = []
        self.raw_count = 0
        self.rejects = Counter()
        self.raw = (DATA / f"raw_pool{number}.jsonl").open("x")
        self.good = (DATA / f"pool{number}.jsonl").open("x")

    def record(self, row, reused=False):
        self.raw_count += 1
        why = rejection(row)
        row.update(rejection=why, replay=False, reused_smoke=reused)
        if row["abc_valid"]:
            row["target_s"] = round(row["T_abc"])
        append(self.raw, row)
        if why:
            self.rejects[why] += 1
        else:
            item = {k: v for k, v in row.items() if k != "raw_abc"}
            self.accepted.append(item)
            append(self.good, item)
        if not reused:
            fresh = sum(not x["reused_smoke"] for x in self.accepted)
            self.progress.update(len(self.accepted), operation="generating", attempts=self.raw_count,
                                 rejected=dict(self.rejects), last_id=row["id"],
                                 fresh_attempts=self.raw_count-(5 if self.number == 1 else 0),
                                 fresh_accepted=fresh, fresh_per_min=fresh*60/max(.001, time.time()-self.progress.start))

    def finish(self):
        self.raw.close()
        self.good.close()
        rows = self.accepted
        n = len(rows)
        if n != self.limit:
            raise RuntimeError(f"pool {self.number} only {n}/{self.limit} after {self.raw_count} attempts")
        wall = time.time()-self.wall_start
        summary = dict(pool=self.number, accepted=n, attempts=self.raw_count,
                       by_source=Counter(r["group"] for r in rows), rejected=self.rejects,
                       natural_outro_fraction=sum(r["outro_source"] == "natural" for r in rows)/n,
                       injected_outro_fraction=sum(r["outro_source"] == "injected" for r in rows)/n,
                       end_reasons=Counter(r["end_reason"] for r in rows),
                       nearest_bucket=Counter(min(BUCKETS, key=lambda b: abs(b-r["target_s"])) for r in rows),
                       wall_s=wall, accepted_per_min=n*60/wall, finished=utc())
        save(DATA / f"pool{self.number}_summary.json", summary)
        self.progress.update(n, operation="complete")
        print(summary, flush=True)


def pool1():
    from r2_native import engine, native
    DATA.mkdir()
    pool = Pool(1)
    stream = candidates()
    for row in read(CHECKS / "smoke_songs.json"):
        pool.record(row, reused=True)
    with engine() as (pipe, workers):
        pending = {}
        pool.progress.update(0, operation="generating", batch_size=20)
        next_id = 0
        pool.progress.start = time.time()
        while len(pool.accepted) < pool.limit:
            while len(pending) < min(20, pool.limit-len(pool.accepted)):
                future = workers.submit(native, next(stream), pipe)
                pending[future] = next_id
                next_id += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for result in sorted(done, key=pending.get):
                del pending[result]
                row = result.result()
                pool.progress.tokens += row["tokens"]
                pool.record(row)
    pool.finish()


def alternatives(source):
    # Keep one variant per source in the first pass. A second pass can use
    # only a different admissible target for the same source.
    rng = random.Random(SEED+2)
    passes = [[], []]
    for r in sorted(source, key=lambda x: x["id"]):
        t = r["T_abc"]
        if not 45 <= t <= 240:
            continue
        options = [max(35, min(280, round(t*ratio))) for ratio in (.75, 1.25)]
        rng.shuffle(options)
        for k, alt in enumerate(v for v in options if abs(v-t) >= 15):
            p = {k: r[k] for k in ("source_id", "artists", "style", "lyrics", "n_lines", "language",
                                     "group", "seed", "template") if k in r}
            passes[k].append(dict(p, id=f"{r['id']}-alt-{alt}", pool=2, parent=r["id"],
                                  natural_s=t, target_s=alt, requested_s=alt))
    for items in passes:
        rng.shuffle(items)
        # Shuffle groups, retaining similar lengths within batches to reduce tail stalls.
        items.sort(key=lambda p: p["target_s"])
        groups = [items[i:i+16] for i in range(0, len(items), 16)]
        rng.shuffle(groups)
        for group in groups:
            yield from group


def pool2():
    import duration_planner as dp
    from r2_decode import symbolic_batch
    pool = Pool(2)
    with (DATA / "pool1.jsonl").open() as src:
        source = list(map(json.loads, src))
    requests = list(alternatives(source))
    if len(requests) < pool.limit:
        raise RuntimeError(f"only {len(requests)} eligible alternatives")
    model = dp.base_model()
    cursor = 0
    while cursor < len(requests) and len(pool.accepted) < pool.limit:
        batch = requests[cursor:cursor+min(16, pool.limit-len(pool.accepted))]
        pool.progress.update(operation="generating", available=len(requests), batch_size=len(batch))
        rows = symbolic_batch(model, batch, "base_guard_v2", pool.progress)
        for p, row in zip(batch, rows):
            pool.record({**p, **row})
        cursor += len(rows)
    pool.finish()
    finalize(source+pool.accepted)


def identity(row):
    return (["artist:"+a for a in row["artists"]] if row["artists"]
            else ["template:"+row["template"]])


def split(rows):
    """Connected components keep collaborations, templates and variants together."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in rows:
        ids = identity(row)
        for a in ids[1:]:
            parent[root(a)] = root(ids[0])
    groups = defaultdict(list)
    for row in rows:
        groups[root(identity(row)[0])].append(row)
    rng = random.Random(SEED+3)
    ids = sorted(groups)
    rng.shuffle(ids)
    # Subset sums over components, targeting 32 of each source group.
    held = set()
    for source in ("qq", "rich"):
        choices = {0: ()}
        for k in ids:
            if groups[k][0]["group"] != source:
                continue
            for size, selection in list(choices.items()):
                choices.setdefault(size+len(groups[k]), selection+(k,))
            if 32 in choices:
                break
        held.update(choices[min(choices, key=lambda n: abs(32-n))])
    train, val = [], []
    for k in ids:
        (val if k in held else train).extend(groups[k])
    count_replay = round(len(train)*.15/.85)
    replay = [dict(r, replay=True, id=r["id"]+"-replay") for r in
              rng.sample([x for x in train if x["pool"] == 1], count_replay)]
    train.extend(replay)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def finalize(rows):
    train, val = split(rows)
    ids, texts, artists = exclusions()
    assert all(r["source_id"] not in ids and r["id"] not in ids and key(r["lyrics"]) not in texts
               and not artists.intersection(r["artists"]) for r in rows)
    assert not {a for r in train for a in identity(r)} & {a for r in val for a in identity(r)}
    assert not {key(r["lyrics"]) for r in train} & {key(r["lyrics"]) for r in val}
    for name, items in [("train", train), ("val", val)]:
        with (DATA / (name+".jsonl")).open("x") as f:
            for r in items:
                append(f, r)
    pools = [read(DATA/f"pool{i}_summary.json") for i in (1, 2)]
    summary = dict(pools=pools, train=len(train), val=len(val), accepted=len(rows),
                   replay=sum(r["replay"] for r in train), seed=SEED,
                   zero_leakage=True, tags="original requested", label="round(T_abc)",
                   native_producer="YuE2-3B vllm + BatchGraphAR base_guard_v2",
                   accepted_per_min=len(rows)*60/sum(p["wall_s"] for p in pools))
    save(DATA/"data_summary.json", summary)
    save(OUT/"data_summary.json", summary)


if __name__ == "__main__":
    {"pool1": pool1, "pool2": pool2}[sys.argv[1]]()
