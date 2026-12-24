"""Whole-song, padding-free batches. Precompute shift indices on CPU to avoid GPU sync."""

import itertools
import json
import random
from dataclasses import dataclass

import numpy as np
import torch
from yue2.protocol import ABC_END, ABC_START, EOD, PROTOCOL_VERSION

from build_qq_dataset import SEED
from tokenize_qq import SPLITS

PACK = 6144
WINDOW = 40960


@dataclass
class Song:
    ids: np.ndarray
    first: int


@dataclass
class Batch:
    ids: torch.Tensor
    positions: torch.Tensor
    cu: torch.Tensor
    idx: torch.Tensor
    y: torch.Tensor
    longest: int

    @property
    def n(self):
        return self.ids.numel()

    @property
    def targets(self):
        return self.y.numel()

    def cuda(self):
        return Batch(
            *(
                x.cuda(non_blocking=True)
                for x in (self.ids, self.positions, self.cu, self.idx, self.y)
            ),
            self.longest,
        )


def load_data(data, model):
    summary = json.loads((data / "summary.json").read_text())
    cache = data / "tokenized"
    meta = json.loads((cache / "summary.json").read_text())
    assert meta["model"] == str(model) and meta["protocol"] == PROTOCOL_VERSION
    assert meta["dataset_created_utc"] == summary["created_utc"]
    assert summary["zero_leakage"] and summary["seed"] == SEED
    sets = {}
    for name in SPLITS:
        with np.load(cache / (name + ".npz"), allow_pickle=False) as a:
            ids, offsets, first = a["ids"], a["offsets"], a["first"]
        songs = [
            Song(ids[start:end], int(i))
            for start, end, i in zip(offsets[:-1], offsets[1:], first, strict=True)
        ]
        info = meta["splits"][name]
        assert len(songs) == info["n"] and len(ids) == info["total"]
        assert max(len(s.ids) for s in songs) == info["longest"] <= PACK
        sets[name] = songs
    return summary, meta, sets


def pack(songs):
    lengths = [len(x.ids) for x in songs]
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    ids = np.concatenate([s.ids for s in songs]).astype(np.int64)
    assert len(ids) <= PACK
    labels = ids.copy()
    positions = np.empty_like(ids)
    for song, start, end in zip(songs, cu[:-1], cu[1:], strict=True):
        first = start + song.first
        assert ids[start] == EOD and ids[first] == ABC_START and ids[end - 1] == ABC_END
        labels[start:first] = -100
        positions[start:end] = np.arange(end - start)
        # At input ABC_START predict abc[0]. At the final ABC token predict ABC_END.
        assert labels[1:][first] == song.ids[song.first + 1] < EOD
        assert labels[1:][end - 2] == ABC_END
    shifted = labels[1:]
    idx = np.flatnonzero(shifted != -100)
    return Batch(
        torch.from_numpy(ids[None]),
        torch.from_numpy(positions[None]),
        torch.from_numpy(cu),
        torch.from_numpy(idx),
        torch.from_numpy(shifted[idx]),
        max(lengths),
    )


def make_batches(songs, epoch):
    # First fit decreasing. Shuffle both bin order and members without dropping tails.
    rng = random.Random(SEED + epoch)
    ordered = list(songs)
    rng.shuffle(ordered)
    ordered.sort(key=lambda s: -len(s.ids))
    bins, space = [], []
    for song in ordered:
        n = len(song.ids)
        i = next((i for i, left in enumerate(space) if n <= left), len(bins))
        if i == len(bins):
            bins.append([])
            space.append(PACK)
        bins[i].append(song)
        space[i] -= n
    rng.shuffle(bins)
    for group in bins:
        rng.shuffle(group)
    batches = [pack(group) for group in bins]
    assert sum(b.n for b in batches) == sum(len(s.ids) for s in songs)
    assert sum(b.targets for b in batches) == sum(len(s.ids) - s.first for s in songs)
    return batches


def windows(batches):
    """Divide into nearly equal token counts, distributing the last partial update."""
    cumsum = np.cumsum([0] + [b.n for b in batches])
    count = max(1, round(cumsum[-1] / WINDOW))
    edges = [int(np.abs(cumsum - t).argmin()) for t in np.linspace(0, cumsum[-1], count + 1)]
    return [batches[i:j] for i, j in itertools.pairwise(edges)]
