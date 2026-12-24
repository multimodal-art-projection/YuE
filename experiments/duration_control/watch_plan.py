"""Single-GPU 5s training telemetry, including an independent progress watchdog."""

import argparse
import collections
import datetime as dt
import json
import subprocess
import time
from pathlib import Path


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def publish(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def monitor(uuid, hours):
    start = low = rolling_low = time.time()
    history = collections.deque(maxlen=12)
    issues = set()
    running = False
    peak = 0
    for tick in range(hours * 720):
        now = time.time()
        state = Path("status.json")
        status = json.loads(state.read_text()) if state.exists() else {}
        alerts = set()
        try:
            values = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    uuid,
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=4,
            )
            util, used = map(int, values.split(","))
            peak = max(peak, used)
            history.append(util)
            avg = round(sum(history) / len(history), 2)
            if util >= 30:
                low = now
            if avg >= 40:
                rolling_low = now
            if now - low >= 600 or now - rolling_low >= 600:
                alerts.add("low_utilization")
        except (subprocess.SubprocessError, ValueError, OSError):
            alerts.add("telemetry_failed")
            util = used = avg = None
        phase = status.get("stage", "preparing")
        if status:
            running = True
            if now - state.stat().st_mtime > 150:
                alerts.add("stale_progress")
            if status["state"] != "running":
                alerts.add(status["state"])
            if phase == "train" and status.get("updates_since_start", 0) > 2:
                if len(history) == 12 and avg is not None and avg < 40:
                    alerts.add("low_training_utilization")
                if status.get("slow"):
                    alerts.add("slow_training")
        elif now - start > 900:
            alerts.add("preparation_timeout")
        if tick == hours * 720 - 1:
            alerts.add("monitor_deadline")
        sample = {
            "t": now,
            "utc": utc(),
            "gpu": uuid,
            "util": util,
            "used_mib": used,
            "peak_mib": peak,
            "avg60": avg,
            "low_s": int(now - low),
            "rolling_low_s": int(now - rolling_low),
            "stage": phase,
            "step": status.get("step", 0),
            "issues": sorted(alerts),
        }
        publish("gpu.json", sample)
        with open("gpu.jsonl", "a") as log:
            print(json.dumps(sample), file=log)
        for issue in sorted(alerts - issues):
            event = dict(sample, event_id=f"plan-{issue}-{int(now)}", event=issue)
            with open("events.jsonl", "a") as log:
                print(json.dumps(event), file=log)
            print(json.dumps(event), flush=True)
        issues = alerts
        if running and status.get("state") in ("ok", "failed", "blocked"):
            break
        time.sleep(max(0, start + 5 * (tick + 1) - time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uuid")
    parser.add_argument("--hours", type=int, required=True)
    args = parser.parse_args()
    monitor(args.uuid, args.hours)
