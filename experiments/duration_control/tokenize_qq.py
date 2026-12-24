"""Offline native tokenization. Never open test.jsonl in this or the training stage."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from yue2.protocol import ABC_END, ABC_START, CONTEXT, EOD, PROTOCOL_VERSION
from yue2.tokenization_yue2 import YuE2TextTokenizer

from build_qq_dataset import DATA, vanilla_pair
from watch_plan import publish

MODEL = Path(
    "/workspace/hf_cache/hub/models--m-a-p--YuE2-3B/snapshots/"
    "8f24312f187763b9854adeec87e437e2b03bbff1"
)
SPLITS = ("train", "val_duration", "val_vanilla")


def encode(tokenizer, pair):
    prompt, abc = map(tokenizer.encode, pair)
    first = 1 + len(prompt)
    ids = np.array([EOD, *prompt, ABC_START, *abc, ABC_END], dtype=np.int32)
    assert abc and ids[first + 1] == abc[0] and ids[-2] == abc[-1]
    assert len(ids) <= CONTEXT, f"native context exceeded: {len(ids)}"
    return ids, first


def tokenize(out, model):
    summary = json.loads((out / "summary.json").read_text())
    cache = out / "tokenized"
    tmp = out / "tokenized.building"
    if cache.exists():
        raise FileExistsError(cache)
    tmp.mkdir()
    tokenizer = YuE2TextTokenizer(model / "qwen.tiktoken")
    meta = {
        "model": str(model),
        "protocol": PROTOCOL_VERSION,
        "seed": summary["seed"],
        "dataset_created_utc": summary["created_utc"],
        "splits": {},
        "labels": "mask EOD and prompt; ABC_START through ABC_END inclusive",
    }
    with ThreadPoolExecutor(6) as pool:
        for name in ("train", "val"):
            with (out / f"{name}.jsonl").open() as f:
                rows = [json.loads(s) for s in f]
            assert len(rows) == summary["splits"][name]["n"]
            for split in SPLITS[:1] if name == "train" else SPLITS[1:]:
                pairs = {
                    r["id"]: vanilla_pair(r) if split == "val_vanilla" else (r["prompt"], r["abc"])
                    for r in rows
                }
                encoded = dict(
                    zip(
                        pairs, pool.map(lambda p: encode(tokenizer, p), pairs.values()), strict=True
                    )
                )
                seqs, starts = zip(*(encoded[r["id"]] for r in rows))
                sizes = np.array(list(map(len, seqs)))
                offsets = np.cumsum(np.r_[0, sizes])
                np.savez(
                    tmp / f"{split}.npz",
                    ids=np.concatenate(seqs),
                    offsets=offsets,
                    first=np.array(starts, dtype=np.int32),
                )
                meta["splits"][split] = {
                    "n": len(rows),
                    "total": int(offsets[-1]),
                    "targets": int(offsets[-1] - sum(starts)),
                    "longest": int(max(sizes)),
                    "over_4096": int((sizes > 4096).sum()),
                    "over_6144": int((sizes > 6144).sum()),
                    "dropped": 0,
                    "truncated": 0,
                }
    publish(tmp / "summary.json", meta)
    tmp.rename(cache)
    print(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    tokenize(args.data, args.model)
