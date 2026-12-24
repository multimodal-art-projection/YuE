"""Detached intern relay and one-shot archive for the assigned Phase 2B evaluation."""

import datetime as dt
import fcntl
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from follow_phase2a import DEST, SSH, write
from watch_plan import utc

ROOT = "/workspace/yue2-exp"
REMOTE = ROOT + "/results_v1"
CHECKPOINTS = ROOT + "/checkpoints/plan_lora_qq2610_v1"
URI = "s3://noiz-storage/data/pengjun/yue2-duration-exp-20261224/v1/"
GPU = "GPU-89987bed-622e-7398-f765-332f4248bb66"
LOCAL = Path("/tmp/yue2-phase2be-67701528")
LIVE = DEST / "phase2b_eval_live.json"
EVENT = DEST / "phase2b_eval_event.json"
RECEIPT = DEST / "phase2b_eval_receipt.json"
RESULTS = DEST / "results_v1"
CONNECTION = [
    "ControlPath=/tmp/yue2-eval-67701528-root-%C" if x.startswith("ControlPath=") else x
    for x in SSH
]
CONNECTION[1:1] = ["-o", "BatchMode=yes"]
IDENTITY = """set -e
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
"""
CHECK = IDENTITY + f"""cd {REMOTE}
if test -s eval_status.json; then cat eval_status.json; else echo '{{}}'; fi
if test -s /tmp/yue2-eval-67701528/watch/gpu.json; then
    cat /tmp/yue2-eval-67701528/watch/gpu.json
else echo '{{}}'; fi
tmux display-message -p -t '=yue2_eval:' '#{{session_name}} #{{pane_pid}}' 2>/dev/null || echo stopped
"""


def safe(text):
    text = re.sub(r"https?://\S+", "[URL omitted]", text, flags=re.I)
    return "\n".join(line for line in text.splitlines()
                     if not re.search(r"secret|credential|authorization|password|access.key|x-amz-", line, re.I))


def remote(cmd):
    return subprocess.check_output([*CONNECTION, cmd], text=True, timeout=16,
                                   stderr=subprocess.DEVNULL)


def snapshot():
    lines = remote(CHECK).splitlines()
    state, gpu = map(json.loads, lines[:2])
    if gpu and gpu.get("gpu") != GPU:
        raise RuntimeError("Unexpected GPU for 67701528")
    pane = lines[2].split() if len(lines) > 2 else []
    pid = int(pane[1]) if pane and pane[0] == "yue2_eval" else None
    return dict(**state, gpu=gpu, tmux_pid=pid, relay_pid=os.getpid(),
                instance_id=67701528, observed_utc=utc())


def event(state, issues):
    item = dict(event_id=f"phase2b-eval-{time.time_ns()}", utc=utc(), issues=sorted(issues),
                task="phase2b-eval", instance_id=67701528, live=str(LIVE),
                stage=state.get("stage"), step=state.get("step"), gpu=state.get("gpu"),
                updated_utc=state.get("updated_utc"), operation=state.get("operation"))
    with (LOCAL / "events.jsonl").open("a") as f:
        print(json.dumps(item), file=f)
    write(EVENT, item)
    print(item["event_id"], item["issues"], flush=True)


def transfer(args, timeout):
    result = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            timeout=timeout, text=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}) " + safe(result.stderr)[-1600:])


def pull(source, destination):
    transfer(["rsync", "-rt", "--timeout=90", "--partial", "-e", shlex.join(CONNECTION[:-1]),
              CONNECTION[-1] + ":" + source + "/", str(destination) + "/"], 1800)


def archive(state):
    pending = DEST / "results_v1.incoming"
    if RESULTS.exists():
        raise FileExistsError(f"Existing results at {RESULTS}")
    pending.mkdir(mode=0o700)
    pull(REMOTE, pending)
    for i in range(1, 4):
        name = f"best-epoch{i}"
        adapter = pending / "adapters" / name
        adapter.mkdir(parents=True)
        pull(CHECKPOINTS + "/" + name, adapter)
        for key in ("adapter_model.safetensors", "adapter_config.json"):
            if not (adapter / key).stat().st_size:
                raise ValueError("Empty adapter artifact " + name + "/" + key)
    results = json.loads((pending / "eval_results.json").read_text())
    if results["status"] != "ok" or results["git_commit"] != state["git_commit"]:
        raise ValueError("Terminal result and remote status disagree")
    for song in results["stage_c"]["renders"]:
        if song["rendered"]:
            for key in ("audio.flac", "score.abc", "meta.json"):
                if not (pending / song["path"] / key).stat().st_size:
                    raise ValueError(f"Empty {key} for {song['id']}")
    pending.rename(RESULTS)
    count = sum(len(files) for _, _, files in os.walk(RESULTS))
    write(LIVE, dict(state, archive_stage="s3", object_count=count))
    transfer(["aws", "s3", "cp", str(RESULTS) + "/", URI, "--recursive", "--only-show-errors",
              "--no-follow-symlinks"], 3600)
    receipt = dict(status="ok", instance_id=67701528, completed_utc=utc(),
                   git_commit=results["git_commit"], best_inference_epoch=results["best_inference_epoch"],
                   best_controlled_tier=results["best_controlled_tier"],
                   summary={stage: results[stage]["summary"] for stage in ("stage_a", "stage_b", "stage_c")},
                   complete_pairs=results["stage_c"]["complete_pairs"],
                   warnings=results["warnings"], fallbacks=results["fallbacks"], remote=REMOTE,
                   local=str(RESULTS), adapters=str(RESULTS / "adapters"),
                   audio_pairs=str(RESULTS / "audio_pairs"), results=str(RESULTS / "eval_results.json"),
                   s3=dict(uri=URI, object_count=count, exit_code=0))
    write(RECEIPT, receipt)
    write(LIVE, dict(state, archive_stage="complete", receipt=str(RECEIPT)))
    event(state, {"complete"})


def follow():
    previous = set()
    failures = 0
    initial_eta = None
    state = {}
    started = time.monotonic()
    try:
        while True:
            tick = time.monotonic()
            try:
                state = snapshot()
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                failures += 1
                if failures == 1:
                    event(state, {"SSH or status read failed"})
                write(LIVE, dict(state, relay_error=safe(str(exc)), relay_errors=failures,
                                 relay_utc=utc()))
                if failures >= 5:
                    raise RuntimeError("Five consecutive remote observation failures") from exc
                time.sleep(4 if failures == 1 else 20)
                continue
            write(LIVE, state)
            issues = set()
            if failures:
                event(state, {"transport recovered"})
                failures = 0
            if state.get("status") == "failed":
                raise RuntimeError(state.get("error", "Remote evaluation failed"))
            if state.get("status") == "ok":
                if state["stage"] != "complete":
                    raise RuntimeError("Premature success status")
                write(LIVE, dict(state, archive_stage="pull"))
                archive(state)
                return
            if not state["tmux_pid"]:
                raise RuntimeError("tmux yue2_eval exited without terminal success")
            gpu = state["gpu"]
            if not gpu or time.time() - gpu["t"] > 15 or gpu["util"] is None:
                issues.add("missing or stale GPU telemetry")
            else:
                issues.update(gpu["issues"])
                if gpu["rolling_low_s"] >= 60:
                    issues.add("rolling utilization <40%")
            if "updated_utc" in state:
                if time.time() - dt.datetime.fromisoformat(state["updated_utc"]).timestamp() > 150:
                    issues.add("stale evaluation status")
                if state.get("warnings"):
                    issues.update(state["warnings"])
                if state.get("fallbacks"):
                    issues.add("OOM fallback")
            if tick - started > 300 and not state.get("first_batch"):
                issues.add("no first batch after five minutes")
            if state.get("first_batch") and initial_eta is None:
                initial_eta = state["elapsed_s"] + state["eta_s"]
            if initial_eta and state["elapsed_s"] + state["eta_s"] > 2 * initial_eta:
                issues.add("projected runtime exceeds 2x first-batch estimate")
            if state.get("batch_tokens", 0) >= 512 and state.get("batch_tok_s", 0) < 80:
                issues.add("AR throughput below half of Phase 1 single-song reference")
            if issues != previous:
                event(state, issues or {"recovered"})
                previous = issues
            time.sleep(max(0, tick + 20 - time.monotonic()))
    except Exception as exc:
        event(state, {"failed", safe(str(exc))[:400]})
        try:
            tail = safe(remote(IDENTITY + f"tail -n 35 {REMOTE}/eval.log"))[-4000:]
        except Exception as error:
            tail = f"Remote log unavailable ({type(error).__name__})"
        write(RECEIPT, dict(status="failed", utc=utc(), instance_id=67701528,
                            error=safe(str(exc)), remote_log_tail=tail, last_status=state,
                            live=str(LIVE), local=str(RESULTS), remote=REMOTE))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    with (LOCAL / "relay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if RECEIPT.exists():
            raise FileExistsError(RECEIPT)
        follow()
