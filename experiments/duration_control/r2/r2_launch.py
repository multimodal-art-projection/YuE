"""One-shot intern handoff. Wait only for fresh, accepted Pool 1 output and telemetry."""
import json
import os
import subprocess
import sys
import time

from r2_common import HERE, OUT, REPO, ROOT, read, save, utc
from follow_r2 import CONNECTION, LIVE, RECEIPT, REMOTE, S3, VERIFY, remote, safe
from r2_filters import rejection

RECORD = ROOT/"r2_launch_receipt.json"
UNIT = "yue2-r2-67701528.service"


def get(*args):
    return subprocess.check_output(args, timeout=15, text=True, stderr=subprocess.STDOUT).strip()


def launch():
    commit = get("git", "-C", str(REPO), "rev-parse", "HEAD")
    branch = get("git", "-C", str(REPO), "branch", "--show-current")
    assert branch == "exp/duration-control-plan-lora"
    assert not get("git", "-C", str(REPO), "status", "--porcelain", "--", "experiments/duration_control/r2")
    assert not any(p.exists() for p in (LIVE, RECEIPT, OUT))
    assert get("systemctl", "show", UNIT, "-p", "ActiveState", "--value") == "inactive"
    print(get(*CONNECTION, f"bash /workspace/yue2-exp/YuE/experiments/duration_control/r2/launch_r2.sh {commit}"),
          flush=True)
    subprocess.run(["systemd-run", "--unit="+UNIT, "--collect", "-p", "UMask=0077",
                    "-p", "WorkingDirectory="+str(ROOT), "--setenv=HOME="+os.environ["HOME"],
                    "--setenv=AWS_PAGER=", sys.executable, "-B", "-u", str(HERE/"follow_r2.py"), commit],
                   timeout=15, check=True)
    deadline = time.monotonic()+225
    last = None
    while time.monotonic() < deadline:
        if RECEIPT.exists():
            raise RuntimeError(read(RECEIPT).get("error", "unexpected terminal state during startup"))
        if not LIVE.exists():
            time.sleep(1)
            continue
        state = read(LIVE)
        if state.get("status") == "failed":
            raise RuntimeError(state.get("error") or state.get("relay_error"))
        gpu = state.get("gpu", {})
        progress = state.get("progress", {})
        mark = (state.get("stage"), progress.get("operation"), progress.get("fresh_accepted"))
        if mark != last:
            print(utc(), mark, gpu.get("util"), gpu.get("avg60"), flush=True)
            last = mark
        if (state.get("stage") == "pool1" and state["git_commit"] == commit
                and state["pid"] == state["tmux_pid"] and not state.get("relay_error")
                and progress.get("fresh_accepted", 0) > 0 and not state["issues"]
                and (gpu.get("avg60") or 0) > 40 and (gpu.get("util") or 0) > 40
                and abs(state["gpu_age_s"]) <= 10 and abs(state["status_age_s"]) <= 10):
            break
        time.sleep(2)
    else:
        raise TimeoutError("no confirmed fresh accepted Pool 1 output and >40% GPU rolling utilization within 225s")
    assert int(get("systemctl", "show", UNIT, "-p", "MainPID", "--value")) == state["relay_pid"]
    assert get("systemctl", "is-active", UNIT) == "active"
    receipt = remote(VERIFY + """
test "$(git -C ../YuE rev-parse HEAD)" = '""" + commit + """'
tmux has-session -t '=yue2_r2'
tmux has-session -t '=yue2_r2_watch'
test -s data/raw_pool1.jsonl
cat preflight/text.json preflight/parity.json preflight/smoke.json
tail -n 1 data/pool1.jsonl
""")
    text, parity, smoke, row = map(json.loads, receipt.splitlines())
    assert row["abc_valid"] and not row["reused_smoke"] and not rejection(row)
    assert row["tokens"] > 0 and row["target_s"] == round(row["T_abc"]) and row["stripped_abc"]
    details = dict(text=text, parity=parity, vllm_smoke=smoke,
                   short_native_bf16_loss_diff=0.009852209756540664,
                   note="Native parity uses all eligible smoke rows. Short rejected rows were also tested with identical dense shapes and independent per-song attention.")
    result = dict(status="launched", stage="pool1", utc=utc(), instance_id=67701528,
                  hostname="b698b8d5faa7", git_commit=commit, remote_commit=commit, branch=branch,
                  tmux="yue2_r2", controller_pid=state["pid"], worker_pid=state["child_pid"],
                  relay_unit=UNIT, relay_pid=state["relay_pid"], gpu_watcher="yue2_r2_watch",
                  live=str(LIVE), final_receipt=str(RECEIPT), local=str(OUT), remote=REMOTE,
                  s3_destination=S3, archive_status="pending", gpu=gpu, progress=progress,
                  preflight=details, first_verified_output={k: row[k] for k in
                    ("id", "pool", "abc_valid", "T_abc", "target_s", "tokens", "seen_outro",
                     "both_rest", "terminal_empty_bars", "meter_switches", "reused_smoke")},
                  decisions=dict(training_target="round(T_abc), both pools",
                                 validation="64 grouped holdout within 640",
                                 comparison="four named symbolic arms plus symmetric T4 screening",
                                 terminal="retain final clock in tokens, prioritize clean ABC_END at expiry"))
    save(RECORD, result)
    print(json.dumps({k: result[k] for k in ("status", "git_commit", "progress", "gpu",
                                            "first_verified_output", "relay_pid", "controller_pid")}))


if __name__ == "__main__":
    os.umask(0o077)
    if RECORD.exists():
        raise FileExistsError(RECORD)
    try:
        launch()
    except Exception as exc:
        error = safe(str(exc) + "\n" + str(getattr(exc, "output", "")))
        try:
            tail = safe(remote(VERIFY+"tail -n 30 pipeline.log"))[-3000:]
        except Exception:
            tail = ""
        save(RECORD, dict(status="failed", utc=utc(), instance_id=67701528, error=error,
                          log_tail=tail, live=read(LIVE) if LIVE.exists() else None))
        raise
