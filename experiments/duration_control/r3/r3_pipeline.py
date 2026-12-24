"""Single writer for status. Every GPU backend runs in an awaited subprocess."""
import argparse
import fcntl
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from r3_common import (CHECKS, DATA, GPU, HERE, OUT, PROMPTS, REPO, ROOT, TARGET_STEPS,
                       read, save, utc)
from r3_native import barrier

BRANCH = "exp/duration-control-plan-lora"
STAGES = {"pool1": ("r3_gen_data.py", "pool1"), "pool2": ("r3_gen_data.py", "pool2"),
          "split": ("r3_gen_data.py", "split"), "train": ("r3_train_lora.py",),
          "eval": ("r3_eval.py",), "audio": ("r3_audio.py",), "done": ()}
EXPECTED = dict(pool1=1200, pool2=2600, split=15, train=1100, eval=600, audio=650, done=0)


def command(*args):
    return subprocess.check_output(args, text=True, timeout=10).strip()


def preflight(commit):
    assert ROOT == Path("/workspace/yue2-exp")
    assert socket.gethostname() == "b698b8d5faa7" and os.getuid() == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert command("nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader") == GPU
    assert command("git", "-C", str(REPO), "rev-parse", "HEAD") == commit
    assert command("git", "-C", str(REPO), "branch", "--show-current") == BRANCH
    assert not command("git", "-C", str(REPO), "status", "--porcelain", "--",
                       "experiments/duration_control/r3")
    sessions = set(command("tmux", "list-sessions", "-F", "#{session_name}").splitlines())
    assert "yue2_r3_watch" in sessions and not sessions.intersection(
        {"yue2_r3_prep", "yue2_r3_assembly", "yue2_r3_gates"})
    text, parity, smoke, reuse = (read(CHECKS / (name+".json")) for name in
                                   ("text", "parity", "smoke", "reuse"))
    assert all(text[k] for k in ("eq", "guard", "weights", "streamed", "round_trip", "vanilla"))
    assert text["story"]["mid_tie"] == text["story"]["mid_section_above_16"] == 0
    assert parity["loss_diff"] < 1e-3 and parity["cross_song_isolation"] == 0.
    assert parity["bidirectional"] == [0., 0.] and parity["target_steps"] == TARGET_STEPS
    assert [parity["lora"][k] for k in ("matched_ar", "matched_nar", "r", "lora_alpha")] == [196, 0, 32, 64]
    assert smoke["valid"] == 5 and smoke["closed"] and not smoke["release"]["vllm_pids"]
    assert smoke["release"]["used_mib"] < 50 and smoke["exit_code"] == 0
    assert reuse["zero_leakage"] and len(read(PROMPTS)) == 36
    prior = read(CHECKS/"gpu.json")
    assert prior["gpu"] == GPU and prior["util"] is not None and abs(time.time()-prior["t"]) < 15
    return barrier()


def completed(label):
    if label in ("pool1", "pool2"):
        assert read(DATA/(label+"_summary.json"))["accepted"] == 1000
    elif label == "split":
        m = read(OUT/"data_summary.json")
        assert m["zero_leakage"] and (m["accepted"], m["val"], m["train"]) == (2000, 160, 2208)
    elif label == "train":
        t = read(OUT/"training.json")
        assert t["finished"] and len(t["validation"]) == 3 and t["steps"] == TARGET_STEPS
        for i in range(1, 4):
            folder = OUT/"checkpoints"/f"epoch{i}"
            assert read(folder/"adapter_config.json")["r"] == 32
            assert (folder/"adapter_model.safetensors").stat().st_size
    elif label == "eval":
        s = read(OUT/"symbolic_summary.json")
        assert len(s["probe"]) == 3 and all(v["n"] == 24 for v in s["symbolic"].values())
    elif label == "audio":
        result = read(OUT/"eval_results.json")
        assert result["status"] == "ok" and len(result["comparison"]["side_by_side"]) == 9
        assert len(result["audio"]) == len(result["semantic_only"]) == 12
        assert (OUT/"eval_summary.md").stat().st_size


def supervise(commit, first, previous):
    order = list(STAGES)
    index = order.index(first)
    start = time.monotonic()
    old = previous.get("stages", {})
    state = dict(status="running", state="running", instance_id=67701528, pid=os.getpid(),
                 git_commit=commit, branch=BRANCH, started_utc=utc(), stage="preflight",
                 stages={k: old[k] for k in order[:index] if k in old}, step=0, from_stage=first)
    current = {}
    last_change = stage_began = last_accepted = start
    last_mark = last_step = None

    def publish(**changes):
        nonlocal last_change, last_mark, last_step, last_accepted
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
        mark = tuple(current.get(k) for k in ("stage", "operation", "step", "decoded_tokens", "attempts"))
        if mark != last_mark:
            last_mark, last_change = mark, now
        if (mark[0], mark[2]) != last_step:
            last_step, last_accepted = (mark[0], mark[2]), now
        age = int(now - last_change)
        if age > (300 if current.get("operation") in ("NAR", "compile") else 165):
            warnings.append("no_progress")
        if state["stage"] in ("pool1", "pool2") and now-last_accepted > 300:
            warnings.append("no_accepted_songs")
        if now-stage_began > 300 and (gpu.get("avg60") or 0) < 40:
            warnings.append("low_rolling_utilization")
        eta = current.get("eta_s")
        elapsed = current.get("elapsed_s", 0)
        if elapsed > 180 and eta is not None and eta+elapsed > 2*EXPECTED.get(state["stage"], 600):
            warnings.append("slow_throughput")
        payload = {**state, "gpu": gpu, "progress": current, "issues": sorted(set(warnings)),
                   "stall_s": age, "t": time.time(), "updated_utc": utc(), "wall_s": now-start,
                   "eta_s": eta, "per_min": current.get("per_min")}
        save(OUT/"status.json", payload)

    try:
        if previous:
            # A terminal status makes watch_plan exit. Publish the new controller
            # identity before restarting its watcher on an explicit resume.
            resume_t = time.time()
            publish()
            if "yue2_r3_watch" not in command("tmux", "list-sessions", "-F", "#{session_name}").splitlines():
                subprocess.run(["tmux", "new-session", "-d", "-s", "yue2_r3_watch", "-c", str(CHECKS),
                                f"exec {sys.executable} -u {HERE.parent}/watch_plan.py {GPU} --hours 4 "
                                ">>monitor.log 2>&1"], check=True)
                for _ in range(40):
                    if (CHECKS/"gpu.json").exists() and read(CHECKS/"gpu.json")["t"] >= resume_t:
                        break
                    time.sleep(.25)
        state["release"] = preflight(commit)
        for stage in order[:index]:
            completed(stage)
        publish()
        for label in order[index:-1]:
            if label in old and old[label].get("exit_code") == 0:
                completed(label)
                state["stages"][label] = old[label]
                continue
            stage_began = time.monotonic()
            current = {"stage": label, "operation": "startup"}
            publish(stage=label, step=0)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
            if label == "train":
                # Resume at the stage boundary. Never load an adapter without
                # its optimizer as if it were a full trainer checkpoint.
                if previous and (OUT/"train_trace.jsonl").exists():
                    backup = OUT/f"interrupted_train_{time.time_ns()}"
                    backup.mkdir()
                    for name in ("train_trace.jsonl", "training.json", "tensorboard", "checkpoints"):
                        if (OUT/name).exists():
                            (OUT/name).rename(backup/name)
                env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            script, *args = STAGES[label]
            print(utc(), "starting", label, "estimated_s", EXPECTED[label], flush=True)
            with subprocess.Popen([sys.executable, "-u", str(HERE/script), *args],
                                  cwd=ROOT, env=env) as child:
                state["child_pid"] = child.pid
                while True:
                    if (OUT/"progress.json").exists():
                        msg = read(OUT/"progress.json")
                        if msg.get("worker_pid") == child.pid:
                            assert msg["stage"] == label
                            current = msg
                            state["step"] = msg["step"]
                    publish()
                    try:
                        code = child.wait(timeout=3)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            state["child_pid"] = None
            released = barrier()
            print(utc(), label, "exit", code, "release", released, flush=True)
            if code:
                raise RuntimeError(f"{label} worker exited {code}. See pipeline.log")
            completed(label)
            state["stages"][label] = dict(exit_code=code, release=released, finished_utc=utc(),
                                          wall_s=time.monotonic()-stage_began)
        final = read(OUT/"eval_results.json")
        current = {"stage": "done", "eta_s": 0}
        print(utc(), "done", final["flacs"], "FLACs", flush=True)
        publish(status="ok", state="ok", stage="done", flacs=final["flacs"])
    except BaseException as exc:
        traceback.print_exc()
        publish(status="failed", state="failed", error=repr(exc))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("commit", nargs="?", default=command("git", "-C", str(REPO), "rev-parse", "HEAD"))
    parser.add_argument("--from", dest="first", choices=STAGES)
    args = parser.parse_args()
    with (OUT/".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(OUT/"status.json") if (OUT/"status.json").exists() else {}
        if prior:
            if not args.first or prior["status"] == "ok" or prior["instance_id"] != 67701528:
                raise FileExistsError("refusing to replace existing run")
            for pid in (prior["pid"], prior.get("child_pid")):
                if pid and Path(f"/proc/{pid}").exists():
                    raise RuntimeError(f"previous PID {pid} still present")
            save(OUT/f"status.{time.time_ns()}.json", prior)
            assert prior["git_commit"] == args.commit
        supervise(args.commit, args.first or "pool1", prior)
