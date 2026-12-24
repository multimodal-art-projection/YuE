"""Direct GET -> zstd -> bounded tar pairing -> ffmpeg. No raw files on disk."""

import collections
import concurrent.futures
import contextlib
import fcntl
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from align_lrc_abc import metadata

ROOT = Path("/workspace/yue2-exp/data_prep")
AUDIO = ROOT / "audio"
PARTS = ROOT / "parts"
CREDENTIALS = Path("/dev/shm/yue2-67701528-urls")


def save(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def convert(meta, audio):
    sid = meta["id"]
    tmp = AUDIO / (sid + ".tmp.flac")
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            "-map_metadata",
            "-1",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "flac",
            "-threads",
            "1",
            "-y",
            str(tmp),
        ],
        input=audio,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    if proc.returncode or tmp.stat().st_size == 0:
        raise RuntimeError("ffmpeg " + sid)
    tmp.replace(AUDIO / (sid + ".flac"))
    save(AUDIO / (sid + ".meta.json"), meta)


def ranges(part):
    """Bounded ordered byte ranges with a per-thread HTTP connection pool."""
    import threading

    import requests

    state = threading.local()
    block = 32 * 2**20

    def fetch(start, end, etag=None):
        if not hasattr(state, "session"):
            state.session = requests.Session()
        for retry in range(4):
            url = (CREDENTIALS / part).read_text().strip()
            headers = {"Range": f"bytes={start}-{end}"}
            if etag:
                headers["If-Match"] = etag
            try:
                with state.session.get(
                    url, headers=headers, timeout=(10, 30), allow_redirects=False, stream=True
                ) as resp:
                    if resp.status_code == 206:
                        total = int(resp.headers["Content-Range"].split("/")[-1])
                        last = min(end, total - 1)
                        if (
                            resp.headers["Content-Range"] == f"bytes {start}-{last}/{total}"
                            and len(resp.content) == last - start + 1
                        ):
                            return resp.content, total, resp.headers["ETag"]
            except requests.RequestException:
                pass
            time.sleep(2**retry)
        raise IOError(f"range failed part {part} at {start}") from None

    first, total, etag = fetch(0, block - 1)
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        queue = collections.deque()
        if total <= block:
            yield first
            return
        for start in range(block, total, block):
            queue.append(pool.submit(fetch, start, min(start + block, total) - 1, etag))
            if first:
                yield first
                first = None
            if len(queue) >= 24:
                yield queue.popleft().result()[0]
        while queue:
            yield queue.popleft().result()[0]


@contextlib.contextmanager
def direct(part):
    started = time.time()
    with subprocess.Popen(["zstd", "-dc"], stdin=-1, stdout=-1, bufsize=2**20) as zstd:

        def feed():
            count = 0
            with zstd.stdin as pipe:
                for data in ranges(part):
                    pipe.write(data)
                    count += len(data)
                    if count % (256 * 2**20) == 0:
                        save(
                            PARTS / (part + ".rate"),
                            dict(bytes=count, MBps=round(count / 1e6 / (time.time() - started), 2)),
                        )

        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            job = pool.submit(feed)
            try:
                yield zstd.stdout
                while zstd.stdout.read(2**20):
                    pass
                job.result()
                if zstd.wait():
                    raise IOError("incomplete download " + part)
            finally:
                zstd.stdout.close()
                if zstd.poll() is None:
                    zstd.terminate()


def extract(part, items, capacity=None, abort=None):
    AUDIO.mkdir(exist_ok=True)
    PARTS.mkdir(exist_ok=True)
    receipt = PARTS / (part + ".json")
    with (PARTS / (part + ".lock")).open("w") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if abort is not None and abort.wait(1):
                    return
                if abort is None:
                    time.sleep(1)
        if receipt.exists():
            return
        if abort is not None and abort.is_set():
            return
        print("extract", part, flush=True)
        start = time.time()
        wanted = {r["id"]: r for r in items if r["part"] == part}
        pending, done = {}, {}
        futures = collections.deque()
        held = 0
        with concurrent.futures.ThreadPoolExecutor(2) as pool, direct(part) as stream:
            with tarfile.open(mode="r|", fileobj=stream, bufsize=2**20) as tf:
                for member in tf:
                    if abort is not None and abort.is_set():
                        raise InterruptedError("stage interrupted")
                    if not member.isfile():
                        continue
                    name = Path(member.name)
                    sid = name.stem
                    if sid not in wanted or name.suffix not in (".json", ".flac"):
                        continue
                    if sid in done:
                        raise ValueError("duplicate " + sid)
                    row = wanted[sid]
                    pair = pending.setdefault(sid, {})
                    if name.suffix in pair:
                        raise ValueError("duplicate member " + sid)
                    if name.suffix == ".json":
                        meta, err = metadata(row, json.load(tf.extractfile(member)))
                        pair.update({".json": meta, "err": err})
                    else:
                        if member.size > 150_000_000:
                            raise ValueError("oversize " + sid)
                        pair[".flac"] = b"" if pair.get("err") else tf.extractfile(member).read()
                        held += len(pair[".flac"])
                        if held > 2_000_000_000:
                            raise MemoryError("excess unpaired audio")
                    if ".flac" not in pair or ".json" not in pair:
                        continue
                    pending.pop(sid)
                    held -= len(pair[".flac"])
                    done[sid] = pair["err"] or "accepted"
                    if not pair["err"] and not (AUDIO / (sid + ".meta.json")).exists():
                        if capacity is not None:
                            capacity()
                        if len(futures) >= 4:
                            futures.popleft().result()
                        futures.append(pool.submit(convert, pair[".json"], pair[".flac"]))
                    if len(done) % 10 == 0 or len(done) == 1:
                        save(
                            PARTS / (part + ".progress"),
                            dict(
                                n=len(done),
                                total=len(wanted),
                                elapsed=time.time() - start,
                                counts=collections.Counter(done.values()),
                            ),
                        )
                    del pair
            for job in futures:
                job.result()
        if set(wanted) != set(done):
            raise ValueError("missing records " + str(len(wanted) - len(done)))
        save(
            receipt,
            dict(
                part=part,
                elapsed=time.time() - start,
                counts=collections.Counter(done.values()),
                items=done,
            ),
        )
        (CREDENTIALS / part).unlink(missing_ok=True)


if __name__ == "__main__":
    extract(sys.argv[1], json.loads((ROOT / "qq_selection_manifest.json").read_text())["items"])
