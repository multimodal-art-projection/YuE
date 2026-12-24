"""Intern relay for Phase 2B. No capacity operations and no credentials refresh."""

import datetime as dt
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from follow_phase2a import DEST, SSH, TASK, write
from watch_plan import utc

LOCAL = Path("/tmp") / (TASK + "-train")
LIVE = DEST / "phase2b_train_live.json"
EVENT = DEST / "phase2b_train_event.json"
RECEIPT = DEST / "phase2b_train_receipt.json"
RUN = "plan_lora_qq2610_v1"
REMOTE = "/workspace/yue2-exp/runs/" + RUN
SESSION = "yue2_train"
CONNECTION = [
    "ControlPath=/tmp/yue2-2bt-67701528-%r-%p" if v.startswith("ControlPath=") else v for v in SSH
]
CHECK = f"""set -e
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
cd {REMOTE}
cat results.json gpu.json
if tmux has-session -t '={SESSION}' 2>/dev/null; then echo alive; else echo stopped; fi
if tmux has-session -t '=yue2_plan_monitor' 2>/dev/null; then echo monitored; else echo stopped; fi
"""


def snapshot():
    lines = subprocess.check_output(
        [*CONNECTION, CHECK], stderr=subprocess.DEVNULL, text=True, timeout=20
    ).splitlines()
    result, gpu = map(json.loads, lines[:2])
    assert gpu["gpu"] == "GPU-89987bed-622e-7398-f765-332f4248bb66"
    return result, gpu, lines[2] == "alive", lines[3] == "monitored"


def mirror():
    """Transfer only appended TB bytes. Publish a whole snapshot on shared storage."""
    directory = DEST / "runs" / RUN
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "--append",
            "--timeout=15",
            "-e",
            shlex.join(CONNECTION[:-1]),
            CONNECTION[-1] + ":" + REMOTE + "/events.out.tfevents.*",
            str(LOCAL) + "/",
        ],
        check=True,
        timeout=20,
        stderr=subprocess.DEVNULL,
    )
    for source in LOCAL.glob("events.out.tfevents.*"):
        pending = directory / (".next-" + source.name)
        shutil.copyfile(source, pending)
        pending.replace(directory / source.name)


def record(issues, event):
    item = dict(event, issues=sorted(issues), event_id=f"phase2b-train-{time.time_ns()}")
    with (LOCAL / "events.jsonl").open("a") as log:
        print(json.dumps(item), file=log)
    write(EVENT, item)
    print(item["event_id"], item["issues"], flush=True)


def finalize(result):
    # Replace only this launch's pending receipt, preserving launch metadata.
    if not RECEIPT.is_file():
        return
    receipt = json.loads(RECEIPT.read_text())
    if receipt["state"] != "running" or receipt["started_utc"] != result["started_utc"]:
        return
    receipt.update(result)
    receipt["monitor"]["terminal_observed_utc"] = utc()
    write(RECEIPT, receipt)


def follow():
    os.umask(0o077)
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.time() + 5 * 3600
        previous = set()
        next_mirror = 0
        completed = 0
        while time.time() < deadline:
            problems = set()
            terminal = False
            event = {"checked_utc": utc(), "task": TASK, "machine": 67701528}
            try:
                result, gpu, alive, monitored = snapshot()
                now = time.time()
                age = now - dt.datetime.fromisoformat(result["updated_utc"]).timestamp()
                metrics = result["training"]
                terminal = result["state"] in ("ok", "failed", "blocked")
                event.update(
                    state=result["state"],
                    stage=result["stage"],
                    alive=alive,
                    monitored=monitored,
                    step=metrics["completed_steps"],
                    eta_s=metrics.get("eta_s"),
                    tok_s=metrics["mean_tok_s"],
                    age_s=round(age, 2),
                    gpu=gpu,
                    results=str(LIVE),
                )
                if terminal:
                    problems.add(result["state"])
                else:
                    if not alive:
                        problems.add("training_stopped")
                    if not monitored or now - gpu["t"] > 16:
                        problems.add("stale_gpu")
                    if age > 120:
                        problems.add("stale_progress")
                    problems.update(gpu["issues"])
                if terminal or now >= next_mirror or completed != metrics["completed_epochs"]:
                    try:
                        mirror()
                        next_mirror = now + 60
                    except (OSError, subprocess.SubprocessError):
                        problems.add("tensorboard_mirror_failed")
                write(LIVE, dict(result, observation=event))
                if completed != metrics["completed_epochs"]:
                    completed = metrics["completed_epochs"]
                    if not terminal:
                        record(problems | {f"epoch_{completed}_complete"}, event)
                if terminal:
                    finalize(result)
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                AssertionError,
                subprocess.SubprocessError,
            ) as exc:
                problems.add("transport_or_status_failure")
                event["error"] = type(exc).__name__
                terminal = False
            if problems != previous:
                record(problems, event)
                previous = problems
            if terminal:
                return
            time.sleep(15 if not problems else 10)
        record({"relay_deadline"}, {"checked_utc": utc(), "task": TASK, "machine": 67701528})


if __name__ == "__main__":
    follow()
