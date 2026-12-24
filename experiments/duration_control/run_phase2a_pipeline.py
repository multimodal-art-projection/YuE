"""Single-writer supervisor for Phase 2A. Run from the dedicated host's venv."""

import fcntl
import json
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gen_hindsight_plans import B
from sheet_worker import QQ, serve
from sheetsage import AUDIO, OUTPUT, PILOT, ROOT, read, save
from split_dataset import merge
from stream_qq import PARTS, extract
from watch_gpu import utc

DIR = Path(__file__).resolve().parent
STATUS = ROOT / "status.json"
NWORKERS = 2
BATCH = 12
LIMIT = 420
MANIFEST = read(ROOT / "qq_selection_manifest.json")
PART_LIST = MANIFEST["parts"]


def filenames(folder, suffix=".json"):
    return {p.name[: -len(suffix)] for p in folder.glob("*" + suffix)}


class Progress:
    def __init__(self):
        self.started = time.time()
        self.estimates = {}
        self.stage = "qq"
        self.completed = filenames(QQ)
        self.valid = sum(read(QQ / (sid + ".json"))["valid"] for sid in self.completed)
        self.extracted = filenames(AUDIO, ".meta.json")
        self.backlog_room = threading.Event()
        self.backlog_room.set()
        self.hindsight = filenames(B)
        self.hvalid = sum(read(B / (sid + ".json"))["valid"] for sid in self.hindsight)
        self.q_pilot = read(PILOT / "sheet_report.json")["batch9"]["songs_per_min"]
        self.b_pilot = read(PILOT / "plan_report.json")["songs_per_min"]
        self.ready = set()
        self.batches = {}
        self.reset_rate(len(self.completed))
        self.last_write = 0
        self.peak = 0
        self.pruned = 0
        self.initial_done = len(self.completed)
        self.initial_b = len(self.hindsight)
        self.started_utc = utc()

    def reset_rate(self, n):
        self.last_progress = time.time()
        self.samples = deque([(self.last_progress, n)])
        self.last_n = n

    def pulse(self, state="running", error=None, force=False):
        now = time.time()
        if not force and now - self.last_write < 29.8:
            return
        telem = read(ROOT / "gpu.json")
        if now - telem["t"] > 10 and state == "running":
            raise RuntimeError("stale GPU monitor")
        self.peak = max(self.peak, telem["used"])
        done = filenames(PARTS)
        for p in done - self.estimates.keys():
            self.estimates[p] = len(read(PARTS / (p + ".json"))["items"])
        scanned = sum(self.estimates.values())
        scanned += sum(read(p)["n"] for p in PARTS.glob("*.progress") if p.stem not in done)
        in_sheet = self.stage == "qq"
        if not in_sheet:
            added = filenames(B) - self.hindsight
            self.hvalid += sum(read(B / (s + ".json"))["valid"] for s in added)
            self.hindsight.update(added)
        n = len(self.completed) if in_sheet else len(self.hindsight)
        if n != self.last_n:
            self.last_progress = now
            self.last_n = n
        while len(self.samples) > 1 and self.samples[1][0] < now - 150:
            self.samples.popleft()
        first, base = self.samples[0]
        rate = (n - base) * 60 / max(0.001, now - first)
        self.samples.append((now, n))
        q_est = max(
            len(self.extracted),
            round(len(self.extracted) / max(1, scanned) * MANIFEST["total_selected"]),
        )
        q_est = min(MANIFEST["total_selected"], q_est)
        hleft = max(0, 1500 - self.hvalid)
        if in_sheet:
            stage_eta = max(0, q_est - n) / (rate or self.q_pilot * NWORKERS)
            eta = stage_eta + hleft / self.b_pilot
        else:
            stage_eta = hleft / (rate or self.b_pilot)
            eta = stage_eta
        if state == "done":
            eta = stage_eta = 0
        status = dict(
            state=state,
            stage=self.stage,
            qq_parts_done=len(done),
            qq_parts_total=len(PART_LIST),
            qq_candidates_scanned=scanned,
            qq_candidates_total=MANIFEST["total_selected"],
            qq_extracted=len(self.extracted),
            qq_projected_extracted=q_est,
            sheetsage_done=len(self.completed),
            sheetsage_valid=self.valid,
            hindsight_done=len(self.hindsight),
            hindsight_valid=self.hvalid,
            songs_per_min=round(rate, 2),
            eta_min=round(eta, 1),
            stage_eta_min=round(stage_eta, 1),
            rate_window_s=round(now - first, 1),
            gpu_util_pct=telem["avg60"],
            gpu_instant_pct=telem["util"],
            gpu_window_s=60,
            low_s=telem["low_s"],
            rolling_low_s=telem["rolling_low_s"],
            vram_used_gib=round(telem["used"] / 2**30, 2),
            disk_free_gb=round(shutil.disk_usage(ROOT).free / 1e9, 2),
            started_utc=self.started_utc,
            updated_utc=utc(),
            error=error,
            stall_s=int(now - self.last_progress),
            queue_depth=len(self.extracted - self.completed),
            gpu_workers_ready=sorted(self.ready),
            batch_size=BATCH,
            worker_batches=self.batches,
            flacs_pruned=self.pruned,
            peak_sampled_gib=round(self.peak / 2**30, 2),
            elapsed_s=round(now - self.started, 1),
            reused_qq=self.initial_done,
            reused_plans=self.initial_b,
        )
        save(STATUS, status)
        with (ROOT / "progress.jsonl").open("a") as f:
            print(json.dumps(status), file=f)
        print(
            "status", status["updated_utc"], self.stage, n, round(rate, 2), telem["avg60"], flush=True
        )
        self.last_write = now


def run_qq(prog):
    ctx = mp.get_context("spawn")
    tasks = ctx.Queue(maxsize=2 * NWORKERS)
    events = ctx.Queue()
    workers = [
        ctx.Process(target=serve, args=(rank, tasks, events), name=f"sheet_{rank}")
        for rank in range(NWORKERS)
    ]
    for proc in workers:
        proc.start()
    stop = threading.Event()

    def capacity():
        while not prog.backlog_room.wait(timeout=2):
            if stop.is_set():
                raise InterruptedError("stop")

    pool = ThreadPoolExecutor(3)
    jobs = {pool.submit(extract, p, MANIFEST["items"], capacity, stop): p for p in PART_LIST}
    sent = set(prog.completed)
    pending = []
    clean = False
    last_scan = 0
    retained = sum(p.stat().st_size for p in AUDIO.glob("*.flac"))
    try:
        while True:
            now = time.time()
            if now - last_scan >= 1:
                for job in list(jobs):
                    if job.done():
                        job.result()
                        print("complete part", jobs.pop(job), flush=True)
                current = filenames(AUDIO, ".meta.json")
                retained += sum(
                    (AUDIO / (s + ".flac")).stat().st_size for s in current - prog.extracted
                )
                prog.extracted = current
                if len(current - prog.completed) > LIMIT:
                    prog.backlog_room.clear()
                else:
                    prog.backlog_room.set()
                for sid in sorted(current - sent):
                    pending.append(read(AUDIO / (sid + ".meta.json")))
                    sent.add(sid)
                pending.sort(key=lambda r: r["seconds"])
                while pending and (len(pending) >= BATCH or not jobs):
                    # Alternate ends to avoid leaving long stragglers at shutdown.
                    chunk = (
                        pending[:BATCH]
                        if (len(sent) - len(pending)) // BATCH % 2 == 0
                        else pending[-BATCH:]
                    )
                    try:
                        tasks.put_nowait(chunk)
                    except queue.Full:
                        break
                    if chunk[0] is pending[0]:
                        del pending[: len(chunk)]
                    else:
                        del pending[-len(chunk) :]
                last_scan = now
                if not jobs and current == prog.completed:
                    break
                for proc in workers:
                    if proc.exitcode is not None:
                        raise RuntimeError(f"{proc.name} exited {proc.exitcode}")
            prog.pulse()
            try:
                kind, rank, payload = events.get(timeout=0.25)
            except queue.Empty:
                continue
            if kind == "error":
                raise RuntimeError(f"sheet worker {rank}: {payload}")
            if kind == "ready":
                prog.ready.add(rank)
            if kind == "batch":
                prog.batches[rank] = payload
                print("worker", rank, payload, flush=True)
            if kind == "result":
                sid, valid = payload
                assert sid not in prog.completed
                prog.completed.add(sid)
                prog.valid += int(valid)
                prog.last_progress = now
                if valid and (retained > 9_500_000_000 or shutil.disk_usage(ROOT).free < 40e9):
                    flac = AUDIO / (sid + ".flac")
                    retained -= flac.stat().st_size
                    flac.unlink()
                    prog.pruned += 1
        for _ in workers:
            tasks.put(None, timeout=5)
        for proc in workers:
            proc.join(timeout=60)
            if proc.exitcode != 0:
                raise RuntimeError(f"{proc.name} shutdown failure")
        clean = True
    finally:
        stop.set()
        prog.backlog_room.set()
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)
        pool.shutdown(wait=clean, cancel_futures=True)


def run_hindsight(prog):
    prog.stage = "hindsight"
    prog.ready.clear()
    prog.reset_rate(len(prog.hindsight))
    prog.pulse(force=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(
        MAX_JOBS="5", TORCHINDUCTOR_COMPILE_THREADS="4", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1"
    )
    with subprocess.Popen(
        [sys.executable, "-u", str(DIR / "gen_hindsight_plans.py")], env=env
    ) as proc:
        try:
            while proc.poll() is None:
                prog.pulse()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                raise RuntimeError(f"hindsight exit {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.terminate()


def main():
    with (ROOT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / "DONE.json").exists():
            return
        for folder in (QQ, B, OUTPUT, AUDIO, PARTS):
            folder.mkdir(exist_ok=True)
        prog = Progress()
        try:
            prog.pulse(force=True)
            if len(filenames(PARTS)) < 24 or prog.extracted != prog.completed:
                run_qq(prog)
            if prog.hvalid < 1500:
                run_hindsight(prog)
            prog.stage = "merge"
            prog.pulse(force=True)
            merge()
            prog.stage = "complete"
            prog.pulse(state="done", force=True)
        except BaseException as exc:
            # Do not include URL-bearing network exceptions in state or logs.
            error = type(exc).__name__
            if isinstance(exc, RuntimeError) and "://" not in str(exc):
                error += " " + str(exc)[:140]
            prog.pulse(state="failed", error=error, force=True)
            traceback.print_tb(exc.__traceback__)
            print(error, flush=True)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
