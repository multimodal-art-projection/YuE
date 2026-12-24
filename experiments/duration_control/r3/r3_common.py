"""One set of paths and counters shared by workers, launch and relay."""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r2"))
from r2_common import (BUCKETS, GPU, PROMPTS, REPO, ROOT, SEED, append, read, save, utc)
from r2_common import OUT as R2

OUT = ROOT / "r3"
DATA = OUT / "data"
CHECKS = OUT / "preflight"
STEPS_PER_EPOCH = 130
EPOCHS = 3
TARGET_STEPS = EPOCHS * STEPS_PER_EPOCH


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def write_rows(path, items):
    tmp = path.with_suffix(".partial")
    with tmp.open("w") as f:
        for item in items:
            append(f, item)
    tmp.replace(path)


class Progress:
    """Time only new work when resuming or starting with accepted native data."""

    def __init__(self, stage, total, unit="songs", initial=0):
        self.stage, self.total, self.unit = stage, total, unit
        self.start = time.time()
        self.initial = self.n = initial
        self.tokens = self.last = 0
        self.stats = {}
        self.update(operation="loading")

    def update(self, completed=None, **stats):
        if completed is not None:
            self.n = completed
        self.stats.update(stats)
        self.last = now = time.time()
        elapsed = max(.001, now - self.start)
        rate = (self.n - self.initial) / elapsed
        obj = dict(t=now, stage=self.stage, step=self.n, total=self.total, unit=self.unit,
                   elapsed_s=round(elapsed, 2), throughput_per_s=rate, per_min=rate*60,
                   eta_s=round((self.total-self.n)/rate) if rate else None,
                   decoded_tokens=self.tokens, worker_pid=os.getpid())
        save(OUT / "progress.json", {**obj, **self.stats})

    def tick(self, *args):
        self.tokens += 1
        if self.tokens % 64 == 0 and time.time() - self.last >= 5:
            self.update()
