"""Intern-side read-only relay for the outer watcher, with bounded signing refresh."""

import datetime
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2]
TASK = "pengjun-yue2-duration-5090-20261224"
LOCAL = Path("/tmp") / (TASK + "-monitor")
SSH = [
    "ssh",
    "-i",
    "/root/.ssh/id_ed25519",
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "UserKnownHostsFile=/dev/null",
    "-o",
    "LogLevel=ERROR",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=2",
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPersist=600",
    "-o",
    "ControlPath=/tmp/yue2-p2a-67701528-%C",
    "-p",
    "40466",
    "root@68.164.57.42",
]
CHECK = """set -e
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
cd /workspace/yue2-exp/data_prep
cat status.json
cat gpu.json
if tmux has-session -t '=yue2_data_prep' 2>/dev/null; then echo alive; else echo stopped; fi
if tmux has-session -t '=yue2_telemetry' 2>/dev/null; then echo monitored; else echo stopped; fi
"""


def write(path, data):
    tmp = path.with_name(path.name + ".next")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def snapshot():
    lines = (
        subprocess.check_output(SSH + [CHECK], stderr=subprocess.DEVNULL, timeout=24)
        .decode()
        .splitlines()
    )
    status, gpu = json.loads(lines[0]), json.loads(lines[1])
    assert gpu["gpu"] == "GPU-89987bed-622e-7398-f765-332f4248bb66"
    return status, gpu, lines[2] == "alive", lines[3] == "monitored"


def follow():
    os.umask(0o077)
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        issues = set()
        refresh_at = time.time() + 4 * 3600
        for _ in range(1440):
            now = time.time()
            event = dict(
                task=TASK,
                machine=67701528,
                checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            )
            problems = set()
            terminal = False
            try:
                status, gpu, alive, monitored = snapshot()
                age = now - datetime.datetime.fromisoformat(status["updated_utc"]).timestamp()
                terminal = status["state"] in ("done", "failed")
                event.update(
                    status=status, alive=alive, monitored=monitored, age_s=round(age), gpu=gpu
                )
                if terminal:
                    problems.add(status["state"])
                else:
                    if not alive:
                        problems.add("pipeline_stopped")
                    if age > 90:
                        problems.add("stale_status")
                    if not monitored or now - gpu["t"] > 10:
                        problems.add("stale_gpu")
                    if status["stall_s"] > 300:
                        problems.add("stalled")
                    if gpu["low_s"] >= 660:
                        problems.add("idle_deadline")
                    if gpu["rolling_low_s"] >= 600:
                        problems.add("low_gpu")
                    if now >= refresh_at and status["qq_parts_done"] < 24:
                        try:
                            parts = ",".join(f"{i:03}" for i in range(1, 25))
                            subprocess.run(
                                [sys.executable, str(HERE / "deliver_urls.py"), parts, *SSH],
                                check=True,
                                stderr=subprocess.DEVNULL,
                                timeout=60,
                            )
                            refresh_at = now + 3600
                        except subprocess.SubprocessError:
                            problems.add("refresh_failed")
            except Exception as exc:
                problems.add("transport_or_status_failure")
                event.update(error=type(exc).__name__)
            event["issues"] = sorted(problems)
            if problems != issues:
                event["event_id"] = f"phase2a-{int(now)}"
                with (LOCAL / "events.jsonl").open("a") as f:
                    print(json.dumps(event), file=f)
                write(DEST / "phase2a_event.json", event)
                print(event["event_id"], event["issues"], flush=True)
                issues = problems
            write(DEST / "phase2a_live.json", event)
            if terminal:
                return
            time.sleep(60)
        write(
            DEST / "phase2a_event.json",
            dict(event_id=f"expiry-{int(time.time())}", task=TASK, issues=["monitor_expired"]),
        )


if __name__ == "__main__":
    follow()
