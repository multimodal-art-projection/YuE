"""Independent single-device monitor for the tmux job. Never controls other processes."""

import argparse
import collections
import datetime
import json
import time
from pathlib import Path

import pynvml as nv


def atomic(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj) + "\n")
    temp.replace(path)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def monitor(uuid):
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByUUID(uuid)
    samples = collections.deque(maxlen=60)
    last_high = last_avg = time.time()
    alerts = set()
    active = False
    for _ in range(24 * 3600):
        t = time.time()
        util = nv.nvmlDeviceGetUtilizationRates(handle).gpu
        used = nv.nvmlDeviceGetMemoryInfo(handle).used
        samples.append(util)
        rolling = sum(samples) / len(samples)
        if util >= 30:
            last_high = t
        if rolling >= 40:
            last_avg = t
        sample = dict(
            t=t,
            utc=utc(),
            gpu=uuid,
            util=util,
            avg60=round(rolling, 2),
            used=used,
            low_s=int(t - last_high),
            rolling_low_s=int(t - last_avg),
        )
        atomic(Path("gpu.json"), sample)
        with open("gpu.jsonl", "a") as log:
            print(json.dumps(sample), file=log)
        issues = set()
        if t - last_avg >= 600:
            issues.add("low_rolling_util")
        if t - last_high >= 660:
            issues.add("idle_deadline")
        if Path("status.json").exists():
            active = True
            status = json.loads(Path("status.json").read_text())
            if t - Path("status.json").stat().st_mtime > 95:
                issues.add("stale_status")
            if status.get("stall_s", 0) > 300:
                issues.add("no_progress")
            if status["state"] != "running":
                issues.add(status["state"])
        for event in issues - alerts:
            item = dict(sample, event=event, event_id=f"{event}-{int(t)}")
            with open("events.jsonl", "a") as f:
                print(json.dumps(item), file=f)
            print(item, flush=True)
        alerts = issues
        if active and ("done" in issues or "failed" in issues):
            return
        time.sleep(max(0.05, 1 + t - time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("uuid")
    monitor(parser.parse_args().uuid)
