"""Campaign locations, atomic publications and the worker-to-supervisor channel."""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(REPO / "src"), str(REPO / "skills/yue2-music/scripts")]
ROOT = REPO.parent
OUT = ROOT / "r2"
DATA = OUT / "data"
CHECKS = OUT / "preflight"
PROMPTS = HERE / "eval_prompts_v2.json"
GPU = "GPU-89987bed-622e-7398-f765-332f4248bb66"
SEED = 831001
BUCKETS = (45, 75, 105, 150, 210, 270)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    tmp = p.with_name(f".{p.name}.{os.getpid()}.next")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(p)


def append(f, data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=f, flush=True)


class Progress:
    def __init__(self, stage, total, unit="songs"):
        self.stage, self.total, self.unit = stage, total, unit
        self.start = time.time()
        self.n = self.tokens = self.last = 0
        self.stats = {}
        self.update(0, operation="loading")

    def update(self, completed=None, **stats):
        if completed is not None:
            self.n = completed
        self.stats.update(stats)
        self.last = now = time.time()
        elapsed = max(.001, now - self.start)
        rate = self.n / elapsed
        obj = dict(t=now, stage=self.stage, step=self.n, total=self.total, unit=self.unit,
                   elapsed_s=round(elapsed, 2), throughput_per_s=rate, per_min=rate*60,
                   eta_s=round((self.total-self.n)/rate) if rate else None,
                   decoded_tokens=self.tokens, worker_pid=os.getpid(), **self.stats)
        save(OUT / "progress.json", obj)
        return obj

    def tick(self, *args):
        self.tokens += 1
        if self.tokens % 64 == 0 and time.time() - self.last >= 5:
            self.update()
