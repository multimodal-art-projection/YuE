"""Native generation, linked counterfactuals and component-disjoint hindsight data."""
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, wait
from itertools import count

from r3_common import (BUCKETS, CHECKS, DATA, OUT, PROMPTS, R2, SEED, Progress, append,
                       read, rows, save, utc, write_rows)
from r2_filters import rejection
from r2_prompts import QQ, key, qq
from r3_protocol import annotate_r3_for_training, prompt_ids, tokenizer
from r3_guard import closing

LIMIT = 1000
BANDS = ((30, 60), (60, 90), (90, 120), (120, 180), (180, 240), (240, 300))
MINIMUM = (140, 160, 160)


def bucket(t):
    for center, (lo, hi) in zip(BUCKETS, BANDS):
        if lo <= t < hi or t == hi == 300:
            return str(center)
    return "overflow" if t > 300 else "underflow"


def quotas(reuse):
    # Retain out-of-band R2 rows without counting them toward a requested bin.
    remaining = LIMIT - sum(MINIMUM) - sum(r["bucket"] in ("underflow", "overflow") for r in reuse)
    q, rem = divmod(remaining, 3)
    return dict(zip(map(str, BUCKETS), (*MINIMUM, q, q+(rem == 2), q+(rem >= 1))))


class Exclusions:
    def __init__(self):
        panel = read(PROMPTS)
        self.ids = {str(p[k]) for p in panel for k in ("id", "source_id")}
        self.templates = {p.get("template") or p["source_id"] for p in panel}
        self.texts = {key(p["lyrics"]) for p in panel}
        split_artists = {s: {a for p in qq(s) for a in p["artists"]} for s in ("val", "test")}
        self.artists = set.union(*split_artists.values())
        self.counts = dict(qq_root=str(QQ), panel=str(PROMPTS), panel_prompts=len(panel),
                           ids=len(self.ids), templates=len(self.templates), lyrics=len(self.texts),
                           excluded_artists=len(self.artists),
                           by_split={s: len(v) for s, v in split_artists.items()})

    def blocked(self, p):
        return (bool(self.artists.intersection(p["artists"])) or p["id"] in self.ids
                or p["source_id"] in self.ids or p.get("parent") in self.ids
                or p.get("template") in self.templates or key(p["lyrics"]) in self.texts)


def admissible(r, source):
    t, alt = source["T_abc"], r["requested_s"]
    low, high = (.65, .80) if alt < t else (1.20, 1.35)
    return (35 <= alt <= 280 and abs(alt-t) >= 15 and r["natural_s"] == t
            and max(35, min(280, round(t*low))) <= alt <= max(35, min(280, round(t*high)))
            and all(source[k] == r[k] for k in ("style", "lyrics", "source_id", "artists")))


def screen(r, exclusions, parents):
    why = rejection(r)
    if why or r.get("truncated"):
        return why or "truncated"
    if exclusions.blocked(r):
        return "leakage"
    if r["pool"] == 2:
        if r["parent"] not in parents or not admissible(r, parents[r["parent"]]):
            return "unmatched"
        r["direction"] = "compressed" if r["requested_s"] < r["natural_s"] else "stretched"
    r.update(target_s=round(r["T_abc"]), bucket=bucket(r["T_abc"]), replay=False)
    tok = tokenizer()
    try:
        ids, first, weights = annotate_r3_for_training(
            prompt_ids(r, tok), r["stripped_abc"], r["target_s"], tok=tok)
    except (ValueError, OverflowError) as e:
        r["annotation_error"] = str(e)
        return "roundtrip"
    end = tok.encode(closing(0))
    r.update(roundtrip=True, zero_prefix=ids[-len(end)-1:-1] == end,
             sequence_tokens=len(ids), weighted_tokens=weights[first:].count(8.))
    return None


def reuse():
    exclusions = Exclusions()
    parents = {}
    result = {"exclusions": exclusions.counts, "zero_leakage": True}
    for i, expected in ((1, 380), (2, 260)):
        eligible, rejected = [], []
        path = R2 / f"data/pool{i}.jsonl"
        for r in rows(path):
            assert r["pool"] == i
            why = screen(r, exclusions, parents)
            if why:
                rejected.append(dict(id=r["id"], reason=why, detail=r.get("annotation_error")))
            else:
                eligible.append({**r, "reused_r2": True})
        assert len(eligible) + len(rejected) == expected
        if i == 1:
            parents = {r["id"]: r for r in eligible}
            result["quotas"] = quotas(eligible)
        write_rows(CHECKS / f"reuse{i}.jsonl", eligible)
        result[f"pool{i}"] = dict(source=str(path), loaded=expected, accepted=len(eligible),
                                  rejected=rejected, buckets=Counter(r["bucket"] for r in eligible))
        print(result[f"pool{i}"], flush=True)
    result["utc"] = utc()
    save(CHECKS / "reuse.json", result)


class Pool:
    """A single append journal owns each decision. Rebuild the accepted view on resume."""
    def __init__(self, number, parents=None):
        DATA.mkdir(exist_ok=True)
        self.start = time.time()
        self.number = number
        self.parents = parents or {}
        self.exclusions = Exclusions()
        self.accepted = list(rows(CHECKS/f"reuse{number}.jsonl"))
        self.reused = len(self.accepted)
        self.buckets = Counter(r["bucket"] for r in self.accepted)
        self.quotas = quotas(self.accepted) if number == 1 else {}
        self.seen = {r["id"] for r in self.accepted}
        self.rejects = Counter()
        self.attempts = self.smoke = self.smoke_attempts = 0
        self.matches = defaultdict(set)
        for r in self.accepted:
            if number == 2:
                self.matches[r["parent"]].add(r["direction"])
        journal = DATA/f"raw_pool{number}.jsonl"
        if journal.exists():
            for r in rows(journal):
                self.apply(r)
        self.raw = journal.open("a")
        self.view = DATA/f"pool{number}.jsonl"
        write_rows(self.view, self.accepted)
        self.good = self.view.open("a")
        self.progress = Progress(f"pool{number}", LIMIT, "accepted_songs", len(self.accepted))
        self.publish("loading")

    @property
    def remaining(self):
        return LIMIT - len(self.accepted)

    def apply(self, r):
        assert r["id"] not in self.seen
        self.seen.add(r["id"])
        self.attempts += 1
        self.smoke_attempts += int(r["from_smoke"])
        if r["rejection"]:
            self.rejects[r["rejection"]] += 1
        else:
            self.buckets[r["bucket"]] += 1
            self.accepted.append({k: v for k, v in r.items() if k != "raw_abc"})
            self.smoke += int(r.get("from_smoke", False))
            if self.number == 2:
                self.matches[r["parent"]].add(r["direction"])

    def record(self, r, smoke=False):
        why = rejection(r)
        if not why and self.number == 1:
            b = bucket(r["T_abc"])
            if self.buckets[b] >= self.quotas.get(b, 0):
                why = "outside_range" if b not in self.quotas else "bucket_full"
        if not why:
            why = screen(r, self.exclusions, self.parents)
        r.update(rejection=why, reused_r2=False, from_smoke=smoke)
        append(self.raw, r)
        self.apply(r)
        if not why:
            append(self.good, self.accepted[-1])
        if not smoke:
            if self.number == 1:
                self.progress.tokens += r["tokens"]
            self.publish("generating", last_id=r["id"], last_rejection=why)

    def publish(self, operation, **stats):
        n = len(self.accepted)
        self.progress.update(n, operation=operation, accepted=n, attempts=self.attempts+self.reused,
                             fresh_attempts=self.attempts-self.smoke_attempts,
                             fresh_accepted=n-self.reused-self.smoke, reused_r2=self.reused,
                             smoke_accepted=self.smoke, rejected=dict(self.rejects),
                             buckets=dict(self.buckets), quotas=self.quotas,
                             matched_pairs=sum(len(v) == 2 for v in self.matches.values()), **stats)

    def finish(self):
        self.raw.close()
        self.good.close()
        assert not self.remaining
        if self.number == 1:
            assert all(self.buckets[k] >= v for k, v in self.quotas.items())
        summary = dict(pool=self.number, accepted=len(self.accepted), reused_r2=self.reused,
                       attempted_new=self.attempts, rejected=self.rejects, buckets=self.buckets,
                       by_source=Counter(r["group"] for r in self.accepted),
                       matched_pairs=sum(len(v) == 2 for v in self.matches.values()),
                       wall_s=time.time()-self.start, finished=utc())
        save(DATA/f"pool{self.number}_summary.json", summary)
        self.publish("complete")
        print(summary, flush=True)


# The small native requests use existing complete lyric templates. Tempo is
# a requested tag only. Never derive it from the teacher's ABC.
LENGTHS = {"45": (4, 6), "75": (7, 9), "105": (10, 12),
           "150": (17, 26), "210": (27, 37), "270": (38, 52)}
TEMPOS = {"45": (122, 145), "75": (110, 138), "105": (100, 125),
          "150": (88, 125), "210": (80, 115), "270": (68, 92)}


class Candidates:
    def __init__(self, pool):
        self.banned = pool.exclusions
        self.ids = pool.seen.copy()
        self.texts = {key(r["lyrics"]) for r in pool.accepted}
        self.real = defaultdict(list)
        self.template = defaultdict(list)
        self.index = count(11000)
        items = list(qq("train"))
        random.Random(SEED+3).shuffle(items)
        for p in items:
            p.update(id="qq-"+p["source_id"])
            if not p["artists"] or p["id"] in self.ids or self.banned.blocked(p):
                continue
            bpm = re.search(r"(\d+) BPM", p["style"])
            for b, (lo, hi) in LENGTHS.items():
                if lo <= p["n_lines"] <= hi and (int(b) >= 120 or bpm and 100 <= int(bpm[1]) <= 145):
                    self.real[b].append(p)
                    break
        self.issued = 0

    def synthetic(self, b):
        from r3_native import rich
        while not self.template[b]:
            p = rich(next(self.index))
            for name, (lo, hi) in LENGTHS.items():
                if lo <= p["n_lines"] <= hi:
                    if len(self.template[name]) < 100:
                        self.template[name].append(p)
                    break
        p = self.template[b].pop()
        lo, hi = TEMPOS[b]
        tempo = lo + p["seed"] % (hi-lo+1)
        p["style"] = re.sub(r"\d+ BPM", f"{tempo} BPM", p["style"])
        if int(b) < 120:
            p["style"] += ", concise arrangement, distinct instrumental outro"
        return p

    def next(self, b):
        while True:
            self.issued += 1
            if self.real[b] and self.issued % 3 == 0:
                p = self.real[b].pop()
                p["seed"] = SEED + 30000 + self.issued
            else:
                p = self.synthetic(b)
            text = key(p["lyrics"])
            if (text and text not in self.texts and p["id"] not in self.ids
                    and not self.banned.blocked(p)):
                self.ids.add(p["id"])
                self.texts.add(text)
                return {**p, "intended_bucket": b}


def pool1():
    from r3_native import engine, native
    pool = Pool(1)
    for r in read(CHECKS/"smoke_songs.json"):
        if r["id"] not in pool.seen:
            pool.record(r, smoke=True)
    if not pool.remaining:
        return pool.finish()
    stream = Candidates(pool)
    pool.publish("loading_vllm")
    with engine() as (pipe, workers):
        pending = {}
        pool.progress.initial = len(pool.accepted)
        pool.progress.start = time.time()
        while pool.remaining:
            needs = {k: q-pool.buckets[k] for k, q in pool.quotas.items() if q > pool.buckets[k]}
            lead = next(iter(needs))
            # Keep the engine saturated; account for requests already in flight.
            # A bounded oversubscription on the last rare bucket prevents a serial tail.
            width = min(20, max(4, 3*pool.remaining))
            assigned = Counter(b for _, b in pending.values())
            while len(pending) < width:
                b = next((k for k, v in needs.items() if assigned[k] < 2*v), lead)
                p = stream.next(b)
                pending[workers.submit(native, p, pipe)] = (stream.issued, b)
                assigned[b] += 1
            pool.publish("generating", batch_size=width, priority_bucket=lead)
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for result in sorted(done, key=pending.get):
                del pending[result]
                pool.record(result.result())
        # No request survives pipe.close(). Preserve all completed attempts.
        for result in pending:
            pool.record(result.result())
    pool.finish()


def option(r, direction, seen):
    t = r["T_abc"]
    # Exhaust a direction's distinct integer targets before abandoning its mate.
    for k in (28, 32, 24, 35, 20, 30, 26, 33, 22, 34, 21, 31, 23, 29, 25, 27):
        ratio = 1 + (-k if direction == "compressed" else k)/100
        target = max(35, min(280, round(t*ratio)))
        name = f'{r["id"]}-alt-{target}'
        if (target < t) != (direction == "compressed") or name in seen or abs(target-t) < 15:
            continue
        p = {k: r[k] for k in ("source_id", "artists", "style", "lyrics", "n_lines",
                               "language", "group", "seed", "template") if k in r}
        return {**p, "id": name, "parent": r["id"], "natural_s": t, "direction": direction,
                "pool": 2, "target_s": target, "requested_s": target}


def alternatives(pool):
    # Close existing pairs first, then open only as many new pairs as needed.
    # Recompute after every pass so a rejected mate gets another feasible ratio.
    mates, pairs, singles = [], [], []
    for r in pool.parents.values():
        have = pool.matches.get(r["id"], set())
        choices = [option(r, d, pool.seen) for d in ("compressed", "stretched") if d not in have]
        choices = [p for p in choices if p]
        if have:
            mates.extend(choices)
        elif len(choices) == 2:
            pairs.append(choices)
        else:
            singles.extend(choices)
    counts = pool.buckets.copy()

    def priority(p):
        b = bucket(p["target_s"])
        return (counts[b], p["target_s"], p["id"])

    jobs = sorted(mates, key=priority)[:pool.remaining]
    counts.update(bucket(p["target_s"]) for p in jobs)
    while pairs and len(jobs)+2 <= pool.remaining:
        i = min(range(len(pairs)), key=lambda i: sum(counts[bucket(p["target_s"])] for p in pairs[i]))
        pair = pairs.pop(i)
        counts.update(bucket(p["target_s"]) for p in pair)
        jobs.extend(pair)
    if len(jobs) < pool.remaining:
        singles.extend(p for pair in pairs for p in pair)
        jobs.extend(sorted(singles, key=priority)[:pool.remaining-len(jobs)])
    return sorted(jobs, key=lambda p: (p["target_s"], p["n_lines"]))


def pool2():
    import duration_planner as dp
    from r2_decode import symbolic_batch
    parents = {r["id"]: r for r in rows(DATA/"pool1.jsonl")}
    assert len(parents) == LIMIT
    pool = Pool(2, parents)
    if not pool.remaining:
        return pool.finish()
    model = dp.base_model()
    while pool.remaining:
        requests = alternatives(pool)
        if not requests:
            raise RuntimeError(f"no admissible alternatives for {pool.remaining} remaining slots")
        cursor = 0
        while cursor < len(requests):
            batch = requests[cursor:cursor+12]
            pool.publish("generating", pending=len(requests)-cursor, batch_size=len(batch))
            results = symbolic_batch(model, batch, "base_guard_v2", pool.progress)
            assert 0 < len(results) <= len(batch)
            for p, r in zip(batch, results):
                pool.record({**p, **r})
            cursor += len(results)
    pool.finish()


def identities(r):
    result = ["artist:"+a for a in r["artists"]]
    if r.get("template"):
        result.append("template:"+r["template"])
    return result + ["source:"+r["source_id"], "lyrics:"+key(r["lyrics"]),
                     "prompt:"+r.get("parent", r["id"])]


def components(items):
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in items:
        ids = identities(r)
        for x in ids[1:]:
            parent[root(x)] = root(ids[0])
    groups = defaultdict(list)
    for r in items:
        groups[root(identities(r)[0])].append(r)
    return groups


def split(items):
    groups = components(items)
    rng = random.Random(SEED+3)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Subset sum retains one balanced solution for every reachable size. Score
    # both duration coverage and usable zero-clock prefixes, favoring short songs.
    targets = (28, 28, 26, 26, 26, 26)
    choices = {0: (0, (), (0,)*6, (0,)*6)}
    for k in keys:
        group = groups[k]
        hist = Counter(r["bucket"] for r in group)
        zero = Counter(r["bucket"] for r in group if r["zero_prefix"])
        for n, (_, subset, prev, probes) in sorted(choices.items(), reverse=True):
            size = n + len(group)
            if size > 160:
                continue
            bins = tuple(a+hist[str(b)] for a, b in zip(prev, BUCKETS))
            counts = tuple(a+zero[str(b)] for a, b in zip(probes, BUCKETS))
            cost = sum((a-t*size/160)**2 for a, t in zip(bins, targets))
            cost += (size-sum(bins))*10 + sum(max(0, min(5, a)-z) for a, z in zip(bins, counts))
            if size not in choices or cost < choices[size][0]:
                choices[size] = (cost, subset+(k,), bins, counts)
    _, selected, bins, probes = choices[160]
    assert min(bins) and min(probes[:3])
    held = set(selected)
    train, val = [], []
    for k in keys:
        (val if k in held else train).extend(groups[k])
    replay = rng.sample([r for r in train if r["pool"] == 1], round(.2*len(train)))
    train += [{**r, "id": r["id"]+"-replay", "replay": True, "parent": r["id"]} for r in replay]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def finalize():
    progress = Progress("split", 2000)
    items = [r for i in (1, 2) for r in rows(DATA/f"pool{i}.jsonl")]
    assert len(items) == len({r["id"] for r in items}) == 2000
    train, val = split(items)
    excluded = Exclusions()
    assert not {a for r in train for a in identities(r)} & {a for r in val for a in identities(r)}
    zero_leakage = not any(excluded.blocked(r) for r in items)
    assert zero_leakage and all(r["roundtrip"] for r in items)
    assert len(train) == 2208 and len(val) == 160
    for name, part in (("train", train), ("val", val)):
        write_rows(DATA/(name+".jsonl"), part)
    summary = dict(pools=[read(DATA/f"pool{i}_summary.json") for i in (1, 2)],
                   accepted=len(items), train=len(train), val=len(val), seed=SEED,
                   train_conditioned=sum(not r["replay"] for r in train),
                   replay=sum(r["replay"] for r in train), zero_leakage=zero_leakage,
                   exclusions=excluded.counts, tags="original requested", label="round(T_abc)",
                   reuse=read(CHECKS/"reuse.json"), val_buckets=Counter(r["bucket"] for r in val),
                   zero_prefixes=Counter(r["bucket"] for r in val if r["zero_prefix"]),
                   train_buckets=Counter(r["bucket"] for r in train if not r["replay"]),
                   intervals=BANDS, producer="YuE2-3B vllm + BatchGraphAR BaseBarGuardV2",
                   finished=utc())
    save(DATA/"data_summary.json", summary)
    save(OUT/"data_summary.json", summary)
    progress.update(len(items), operation="complete")


if __name__ == "__main__":
    {"reuse": reuse, "pool1": pool1, "pool2": pool2, "split": finalize}[sys.argv[1]]()
