"""Intern-only systemd relay, progress watchdog and one-way result publisher."""
import fcntl
import os
import re
import shlex
import subprocess
import sys
import time
import json
from pathlib import Path

from r3_common import GPU, OUT, ROOT, read, save, utc
from follow_phase2a import SSH

REMOTE = "/workspace/yue2-exp/r3"
LOCAL = Path("/tmp/yue2-r3-67701528")
S3 = "s3://noiz-storage/data/pengjun/yue2-duration-exp-20261224/v3/"
LIVE = ROOT / "r3_live.json"
RECEIPT = ROOT / "r3_receipt.json"
CONNECTION = ["ControlPath=/tmp/yue2-r3-67701528-%C" if x.startswith("ControlPath=")
              else x for x in SSH]
CONNECTION[1:1] = ["-o", "BatchMode=yes"]
VERIFY = f'''set -eu
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
cd {REMOTE}
'''
CHECK = VERIFY + r'''
cat status.json
cat preflight/gpu.json
date +%s
tmux display-message -p -t '=yue2_r3:' '#{session_name} #{pane_pid}' 2>/dev/null || true
'''


def safe(text):
    return "\n".join(re.sub(r"https?://\S+", "[redacted]", line) for line in text.splitlines()
                     if not re.search("credential|secret|password|authorization|access.key|x-amz-", line, re.I))


def remote(command):
    return subprocess.check_output([*CONNECTION, command], timeout=20, text=True,
                                   stderr=subprocess.DEVNULL)


def observe(commit):
    lines = remote(CHECK).splitlines()
    state, gpu = map(json.loads, lines[:2])
    now = int(lines[2])
    if state["git_commit"] != commit or gpu["gpu"] != GPU or state["instance_id"] != 67701528:
        raise RuntimeError("unexpected remote identity, GPU or revision")
    pane = lines[3].split() if len(lines) > 3 else []
    pid = int(pane[1]) if pane and pane[0] == "yue2_r3" else None
    state.update(gpu=gpu, tmux_pid=pid, relay_pid=os.getpid(), observed_utc=utc(),
                 status_age_s=now-int(state["t"]), gpu_age_s=now-int(gpu["t"]))
    return state


def event(state, issues):
    item = dict(event_id=f"r3-{time.time_ns()}", utc=utc(), task="YuE2 Round 3",
                instance_id=67701528, issues=sorted(issues), live=str(LIVE),
                stage=state.get("stage"), step=state.get("step"), gpu=state.get("gpu"),
                status_age_s=state.get("status_age_s"), updated_utc=state.get("updated_utc"))
    with (LOCAL/"events.jsonl").open("a") as log:
        print(json.dumps(item), file=log)
    save(LOCAL/"event.json", item)
    save(OUT/"event.json", item)
    print(json.dumps(item), flush=True)


def execute(argv, timeout):
    result = subprocess.run(argv, text=True, timeout=timeout, stderr=subprocess.PIPE,
                            stdout=subprocess.DEVNULL)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} exit {result.returncode} "+safe(result.stderr)[-1500:])


def pull(path, destination, timeout):
    execute(["rsync", "-rt", "--timeout=90", "--partial-dir=.partial", "--exclude=.controller.lock",
             "--exclude=/preflight/status.json", "--exclude=/preflight/assembly/gpu.json",
             "-e", shlex.join(CONNECTION[:-1]), CONNECTION[-1]+":"+path+"/",
             str(destination)+"/"], timeout)


def archive(state, s3):
    save(LIVE, dict(state, archive_stage="pull"))
    pull(REMOTE, OUT, 1800)
    result = read(OUT/"eval_results.json")
    assert len(result["audio"]) == len(result["semantic_only"]) == 12
    training = read(OUT/"training.json")
    data = read(OUT/"data_summary.json")
    if result["status"] != "ok" or read(OUT/"status.json")["git_commit"] != state["git_commit"]:
        raise ValueError("terminal metadata mismatch")
    for i in range(1, 4):
        folder = OUT/"checkpoints"/f"epoch{i}"
        for key in ("adapter_config.json", "adapter_model.safetensors"):
            if not (folder/key).stat().st_size:
                raise ValueError(f"empty {folder/key}")
    flacs = [r["path"] for r in result["audio"] if r["rendered"]]
    if len(set(flacs)) != result["flacs"] or any(not (OUT/path).stat().st_size for path in flacs):
        raise ValueError("incomplete rendered audio transfer")
    save(LIVE, dict(state, archive_stage="s3"))
    command = ["aws", "s3", "cp", str(OUT)+"/", S3, "--recursive", "--only-show-errors",
               "--no-follow-symlinks", "--exclude", "event.json"]
    try:
        sent = subprocess.run(command, text=True, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              timeout=3600)
    except subprocess.TimeoutExpired as exc:
        s3["exit_code"] = 124
        raise RuntimeError("S3 upload timeout") from exc
    s3["exit_code"] = sent.returncode
    if sent.returncode:
        raise RuntimeError(f"S3 upload failed ({sent.returncode}) "+safe(sent.stderr)[-1500:])
    count = sum(1 for base, _, names in os.walk(OUT) for name in names if name != "event.json")
    receipt = dict(status="ok", utc=utc(), instance_id=67701528, git_commit=state["git_commit"],
                   local=str(OUT), remote=REMOTE, comparison=result["comparison"],
                   validation=training["validation"], flacs=len(flacs), planned_flacs=12,
                   render_misses=[{k: r.get(k) for k in ("id", "arm", "error")}
                                  for r in result["audio"] if not r["rendered"]],
                   data=data, s3=dict(uri=S3, exit_code=0, files=count))
    save(RECEIPT, receipt)
    save(LIVE, dict(state, archive_stage="complete", receipt=str(RECEIPT)))
    event(state, {"complete"})


def follow(commit):
    previous, state = set(), {}
    s3 = dict(uri=S3, exit_code=None)
    failures = 0
    mirrored = 0
    try:
        while True:
            try:
                state = observe(commit)
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
                failures += 1
                if failures == 1:
                    event(state, {"remote read failed"})
                save(LIVE, dict(state, relay_error=safe(str(exc)), relay_errors=failures,
                                relay_utc=utc()))
                if failures >= 5:
                    raise RuntimeError("five consecutive remote status failures") from exc
                time.sleep(4 if failures == 1 else 15)
                continue
            if failures:
                event(state, {"transport recovered"})
                failures = 0
            save(LOCAL/"latest.json", state)
            save(LIVE, state)
            if state["status"] == "ok":
                if state["stage"] != "done":
                    raise RuntimeError("premature success")
                archive(state, s3)
                return
            if state["status"] != "running":
                raise RuntimeError(state.get("error", state["status"]))
            if state["tmux_pid"] != state["pid"]:
                raise RuntimeError("controller disappeared or changed identity")
            issues = set(state["issues"])
            if abs(state["status_age_s"]) > 30:
                issues.add("stale controller")
            if abs(state["gpu_age_s"]) > 16 or state["gpu"]["util"] is None:
                issues.add("stale GPU telemetry")
            if (state["gpu"].get("low_s") or 0) >= 600:
                issues.add("GPU idle deadline")
            if state["wall_s"] > 12400:
                issues.add("over twice campaign ETA")
            if state["stage"] == "train" and state["step"] > 0 and time.monotonic()-mirrored > 60:
                try:
                    pull(REMOTE+"/tensorboard", OUT/"tensorboard", 30)
                    mirrored = time.monotonic()
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    issues.add("TensorBoard mirror failed")
            if state["wall_s"] > 3.5*3600:
                issues.add("watcher deadline approaching")
            if issues != previous:
                event(state, issues or {"recovered"})
                previous = issues
            time.sleep(5 if state["stage"] == "pool1" and state["progress"].get("fresh_accepted", 0) < 20 else 15)
    except Exception as exc:
        error = safe(str(exc))[:1800]
        try:
            tail = safe(remote(VERIFY+"tail -n 45 pipeline.log"))[-4000:]
        except Exception as read_error:
            tail = f"remote log unavailable: {type(read_error).__name__}"
        failure = dict(status="failed", instance_id=67701528, utc=utc(), error=error,
                       log_tail=tail, last_status=state, remote=REMOTE, local=str(OUT),
                       git_commit=commit, s3=s3)
        save(RECEIPT, failure)
        save(LIVE, dict(state, status="failed", relay_error=error))
        event(state, {"failed", error[:300]})
        raise


if __name__ == "__main__":
    os.umask(0o077)
    LOCAL.mkdir(exist_ok=True, mode=0o700)
    with (LOCAL/"relay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if RECEIPT.exists():
            raise FileExistsError(RECEIPT)
        OUT.mkdir(exist_ok=True, mode=0o700)
        follow(sys.argv[1])
