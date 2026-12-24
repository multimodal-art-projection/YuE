"""Single tmux controller. Each CUDA backend lives in a separate, awaited process."""
import fcntl
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from r2_common import CHECKS, DATA, GPU, HERE, OUT, PROMPTS, REPO, ROOT, read, save, utc
from r2_native import barrier

BRANCH = "exp/duration-control-plan-lora"
STAGES = (("pool1", "r2_gen_data.py", "pool1"),
          ("pool2", "r2_gen_data.py", "pool2"),
          ("train", "r2_train_lora.py"),
          ("eval", "r2_eval.py"))
EXPECTED = dict(pool1=900, pool2=800, train=420, eval_symbolic=740, eval_audio=900, eval_T4=420)


def command(*args):
    return subprocess.check_output(args, text=True, timeout=10).strip()


def preflight(commit, eval_only=False):
    assert ROOT == Path("/workspace/yue2-exp")
    assert socket.gethostname() == "b698b8d5faa7" and os.getuid() == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert command("nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader") == GPU
    assert command("git", "-C", str(REPO), "rev-parse", "HEAD") == commit
    assert command("git", "-C", str(REPO), "branch", "--show-current") == BRANCH
    assert not command("git", "-C", str(REPO), "status", "--porcelain", "--",
                       "experiments/duration_control/r2")
    if eval_only:
        assert read(OUT/"data_summary.json")["accepted"] == 640
        assert len(read(OUT/"training.json")["validation"]) == 4
        assert all((OUT/"checkpoints"/f"epoch{i}"/"adapter_model.safetensors").stat().st_size
                   for i in range(1, 4))
    else:
        assert not any((OUT/p).exists() for p in ("status.json", "data", "checkpoints", "progress.json"))
    sessions = set(command("tmux", "list-sessions", "-F", "#{session_name}").splitlines())
    assert "yue2_r2_watch" in sessions and not sessions.intersection({"yue2_r2_prep", "yue2_r2_assembly"})
    text, parity, smoke = (read(CHECKS / (name+".json")) for name in ("text", "parity", "smoke"))
    assert text["bpe"] == 3 and all(text[k] for k in ("guard", "weights", "streamed", "round_trip"))
    assert parity["loss_diff"] < 1e-3 and parity["cross_song_isolation"] == 0.
    assert parity["short"]["loss_diff"] < 1e-3
    assert smoke["valid"] == 5 and smoke["closed"] and not smoke["release"]["vllm_pids"]
    assert len(read(PROMPTS)) == 36
    prior = read(CHECKS/"gpu.json")
    assert prior["gpu"] == GPU and prior["util"] is not None and abs(time.time()-prior["t"]) < 15
    return barrier()


def supervise(commit, eval_only=False):
    start = time.monotonic()
    prior_stages = {}
    if eval_only and (OUT/"status.attempt1_failed.json").exists():
        try:
            old = read(OUT/"status.attempt1_failed.json").get("stages", {})
            prior_stages = {k: v for k, v in old.items() if k in ("pool1", "pool2", "train")}
        except Exception:
            prior_stages = {}
    state = dict(status="running", state="running", instance_id=67701528, pid=os.getpid(),
                 git_commit=commit, branch=BRANCH, started_utc=utc(), stages=prior_stages,
                 step=0, resumed_eval_only=eval_only)
    current = {}
    last_change = start
    stage_began = start
    previous = None

    def publish(**changes):
        nonlocal current, last_change, previous
        state.update(changes)
        now = time.monotonic()
        warnings = []
        try:
            gpu = read(CHECKS/"gpu.json")
            if gpu["gpu"] != GPU or abs(time.time()-gpu["t"]) > 16 or gpu["util"] is None:
                warnings.append("telemetry_unavailable")
            warnings.extend(x for x in gpu["issues"] if x not in ("preparation_timeout", "ok"))
        except (OSError, ValueError) as e:
            gpu = {"error": str(e)}
            warnings.append("telemetry_unavailable")
        mark = (current.get("stage"), current.get("operation"), current.get("step"),
                current.get("decoded_tokens"), current.get("attempts"))
        if mark != previous:
            previous, last_change = mark, now
        age = int(now - last_change)
        if age > (300 if current.get("operation") in ("NAR", "compile") else 165):
            warnings.append("no_progress")
        if now-stage_began > 300 and (gpu.get("avg60") or 0) < 40:
            warnings.append("low_rolling_utilization")
        eta = current.get("eta_s")
        if eta is not None and current.get("elapsed_s", 0) > 180:
            if eta+current["elapsed_s"] > 2*EXPECTED.get(current.get("stage"), 3300):
                warnings.append("slow_throughput")
        payload = dict(**state, gpu=gpu, progress=current, issues=sorted(set(warnings)),
                       stall_s=age, t=time.time(), updated_utc=utc(), wall_s=now-start,
                       eta_s=eta, per_min=current.get("per_min"))
        save(OUT/"status.json", payload)

    try:
        state.update(stage="preflight", release=preflight(commit, eval_only=eval_only))
        publish()
        stages = (("eval", "r2_eval.py"),) if eval_only else STAGES
        for label, script, *args in stages:
            stage_began = time.monotonic()
            current = {"stage": label, "operation": "startup"}
            state.update(stage=label, step=0)
            publish()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
            if label == "train":
                env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            print(utc(), "starting", label, flush=True)
            with subprocess.Popen([sys.executable, "-u", str(HERE/script), *args],
                                  cwd=ROOT, env=env) as child:
                state["child_pid"] = child.pid
                while True:
                    if (OUT/"progress.json").exists():
                        msg = read(OUT/"progress.json")
                        if msg.get("worker_pid") == child.pid:
                            if current["stage"] != msg["stage"]:
                                stage_began = time.monotonic()
                            current = msg
                            state.update(stage=msg["stage"], step=msg["step"])
                    publish()
                    try:
                        code = child.wait(timeout=3)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            released = barrier()
            state["child_pid"] = None
            state["stages"][label] = dict(exit_code=code, release=released, finished_utc=utc())
            if code:
                raise RuntimeError(f"{label} worker exited {code}. See pipeline.log")
            if label == "pool1":
                assert read(DATA/"pool1_summary.json")["accepted"] == 380
            if label == "pool2":
                assert read(OUT/"data_summary.json")["accepted"] == 640
            if label == "train":
                assert len(read(OUT/"training.json")["validation"]) == 4
                assert all((OUT/"checkpoints"/f"epoch{i}"/"adapter_model.safetensors").stat().st_size
                           for i in range(1, 4))
        final = read(OUT/"eval_results.json")
        assert len(final["audio"]) == 36 and len(final["semantic_only"]) == 24
        current = {"stage": "complete", "eta_s": 0}
        print(utc(), "evaluation complete", final["flacs"], "FLACs", flush=True)
        publish(status="ok", state="ok", stage="complete", flacs=final["flacs"])
    except BaseException as exc:
        traceback.print_exc()
        publish(status="failed", state="failed", error=repr(exc))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    eval_only = "--eval-only" in sys.argv[2:]
    with (OUT/".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not eval_only and (OUT/"status.json").exists():
            raise FileExistsError("refusing to overwrite existing run")
        supervise(sys.argv[1], eval_only=eval_only)
