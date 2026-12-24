"""Consume bounded batches, overlapping CPU decode and notation with GPU work."""

import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from align_lrc_abc import qq
from sheetsage import ROOT, export_one, load, save, song

QQ = ROOT / "qq"


def finish(model, meta, duration, tokens):
    result = export_one(model, meta, duration, tokens)
    if len(tokens) > model.max_output_seq_len:
        result["warnings"].append("native token limit reached")
    row = qq(meta, result)
    save(QQ / (meta["id"] + ".json"), row)
    return meta["id"], row["valid"]


def serve(rank, tasks, events):
    try:
        import torch

        from batch_sheet import generate

        torch.set_num_threads(1)
        model = load()
        events.put(("ready", rank, os.getpid()))
        with ThreadPoolExecutor(3) as workers, ThreadPoolExecutor(1) as loader:
            import queue
            import threading

            stop = threading.Event()

            def prepare():
                while not stop.is_set():
                    try:
                        batch = tasks.get(timeout=1)
                        break
                    except queue.Empty:
                        pass
                else:
                    return None
                if batch is None:
                    return None
                return batch, [workers.submit(song, model, m) for m in batch]

            work = prepare()
            try:
                while work is not None:
                    metas, decoded = work
                    started = time.time()
                    waves, durations = zip(*(f.result() for f in decoded))
                    future = loader.submit(prepare)
                    streams = generate(model, waves, durations)
                    del waves, decoded
                    pending = [
                        workers.submit(finish, model, m, d, t)
                        for m, d, t in zip(metas, durations, streams)
                    ]
                    events.put(
                        (
                            "batch",
                            rank,
                            dict(
                                size=len(metas),
                                elapsed_s=time.time() - started,
                                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                            ),
                        )
                    )
                    # Collect before waiting on the next batch, including the tail.
                    for f in pending:
                        events.put(("result", rank, f.result()))
                    pending.clear()
                    work = future.result()
            finally:
                stop.set()
        events.put(("exit", rank, None))
    except BaseException as exc:
        traceback.print_exc()
        events.put(("error", rank, type(exc).__name__))
        raise
