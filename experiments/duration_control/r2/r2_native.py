"""Native plan worker. Always invoke with the integer CUDA index in a fresh process."""
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from r2_common import CHECKS, GPU, PROMPTS, SEED, read, save, utc
from r2_prompts import count, key

if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
    raise RuntimeError("native worker requires CUDA_VISIBLE_DEVICES=0")


def rich(i):
    from gen_hindsight_plans import request
    r = request(i)
    colors = ("a spare opening, stacked harmonies on the refrain",
              "a warm close vocal, high answering strings, gradual crescendo",
              "soft syncopation, dry drums, a sudden break before the last chorus",
              "live room sound, a short instrumental answer to the lead",
              "hushed verses, a wide stereo chorus and a gentle coda",
              "layered backing voices, bright rhythm section, restrained final cadence")
    lyrics = r["lyrics"]
    if r["n_lines"] == 44 and i % 3:
        lyrics += "\n\n[Chorus]\n" + "\n".join([s for s in lyrics.splitlines()
                                                  if s and not s.startswith("[")][:2+2*(i % 3 == 2)])
    return dict(id=f"native-{i}", source_id=r["id"], template=r["template"], artists=[],
                seed=r["seed"], language=r["rich_tags"][0], group="rich", n_lines=count(lyrics),
                style=r["style"] + ", " + colors[(i//3) % len(colors)], lyrics=lyrics)


@contextmanager
def engine():
    from yue2 import YuE2Pipeline
    from yue2.fast import preload_vllm
    import duration_planner as dp
    pipe = YuE2Pipeline(dp.MODEL, dp.VAE, backend="vllm", device="cuda", progress=False,
                        verify_hashes=False, vllm_max_num_seqs=20, vllm_gpu_memory_utilization=.76)
    try:
        preload_vllm(pipe)
        print("vLLM ready", utc(), flush=True)
        with ThreadPoolExecutor(20) as workers:
            yield pipe, workers
    finally:
        pipe.close()
        print("pipe.close() returned", utc(), flush=True)


def native(p, pipe):
    from r2_protocol import describe
    plan = pipe.plan(style=p["style"], lyrics=p["lyrics"], seed=p["seed"], id=p["id"])
    if plan.timing["backend_actual"] != "vllm":
        raise RuntimeError("unexpected non-vLLM plan")
    row = describe(plan.abc, plan.truncated, end_reason="token_limit" if plan.truncated
                   else "sampled_abc_end")
    return dict(**p, **row, pool=1, tokens=plan.timing["output_tokens"],
                wall_s=plan.timing["seconds"])


def smoke():
    prompts = read(PROMPTS)
    inputs = [rich(i) for i in (0, 1, 3, 5, 6)]
    assert not {key(p["lyrics"]) for p in inputs} & {key(p["lyrics"]) for p in prompts}
    start = time.time()
    with engine() as (pipe, workers):
        results = list(workers.map(lambda p: native(p, pipe), inputs))
    save(CHECKS / "smoke_songs.json", results)
    valid = [r["abc_valid"] and r["tokens"] > 0 and bool(r["raw_abc"]) for r in results]
    print("smoke", [(r["id"], r.get("error"), r["tokens"]) for r in results], flush=True)
    if not all(valid):
        raise RuntimeError("invalid native smoke output")
    save(CHECKS / "smoke.json", dict(valid=sum(valid), backend="vllm", cuda_visible_devices="0",
                                     seconds=time.time()-start, closed=True, utc=utc()))


def barrier():
    """Run only in the supervisor after wait(), never inside the worker."""
    import pynvml as nv
    nv.nvmlInit()
    try:
        card = nv.nvmlDeviceGetHandleByUUID(GPU)
        for _ in range(60):
            pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(card)]
            used = nv.nvmlDeviceGetMemoryInfo(card, version=nv.nvmlMemory_v2).used / 2**20
            stray = []
            for path in Path("/proc").glob("[0-9]*/comm"):
                try:
                    if "vllm" in path.read_text().lower():
                        state = (path.parent / "stat").read_text().rsplit(")", 1)[1].split()[0]
                        if state != "Z":
                            stray.append(int(path.parent.name))
                except (FileNotFoundError, ProcessLookupError):
                    pass
            if not pids and not stray and used < 128:
                return dict(utc=utc(), compute_pids=pids, vllm_pids=stray, used_mib=used)
            time.sleep(.5)
        raise RuntimeError(f"GPU not released: compute={pids}, vllm={stray}, used_mib={used}")
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["smoke-worker"]:
        smoke()
    elif sys.argv[1:] == ["smoke"]:
        barrier()
        result = subprocess.run([sys.executable, "-u", __file__, "smoke-worker"])
        cleanup = barrier()
        print("barrier", cleanup)
        result.check_returncode()
        save(CHECKS / "smoke.json", dict(read(CHECKS / "smoke.json"), release=cleanup))
    else:
        raise ValueError(sys.argv[1:])
