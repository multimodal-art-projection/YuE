"""Fresh vLLM process only. Validate its teardown from the parent process."""
import os
import subprocess
import sys
import time

from r3_common import CHECKS, PROMPTS, read, save, utc
from r2_native import barrier as native_barrier, engine, rich
from r2_prompts import key
from r2_protocol import describe


def barrier():
    released = native_barrier()
    if released["used_mib"] >= 50:
        raise RuntimeError(f"VRAM still in use: {released}")
    return released


def native(p, pipe):
    plan = pipe.plan(style=p["style"], lyrics=p["lyrics"], seed=p["seed"], id=p["id"])
    if plan.timing["backend_actual"] != "vllm":
        raise RuntimeError("unexpected non-vLLM plan")
    row = describe(plan.abc, plan.truncated, end_reason="token_limit" if plan.truncated
                   else "sampled_abc_end")
    return {**p, **row, "pool": 1, "tokens": plan.timing["output_tokens"],
            "wall_s": plan.timing["seconds"]}


def smoke_worker():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    inputs = []
    for i in range(10000, 10200):
        p = rich(i)
        if ((p["n_lines"] <= 12 and len(inputs) < 3)
                or (24 <= p["n_lines"] <= 32 and len(inputs) >= 3)):
            inputs.append(p)
        if len(inputs) == 5:
            break
    assert len(inputs) == 5
    assert not {key(p["lyrics"]) for p in inputs} & {key(p["lyrics"]) for p in read(PROMPTS)}
    start = time.time()
    with engine() as (pipe, workers):
        results = list(workers.map(lambda p: native(p, pipe), inputs))
    save(CHECKS / "smoke_songs.json", results)
    valid = [r["abc_valid"] and r["tokens"] > 0 and bool(r["raw_abc"]) for r in results]
    print([(r["id"], r.get("error"), r["tokens"]) for r in results], flush=True)
    if not all(valid):
        raise RuntimeError("invalid native smoke output")
    save(CHECKS / "smoke_worker.json", dict(valid=sum(valid), backend="vllm", cuda_visible_devices="0",
                                           seconds=time.time()-start, closed=True, utc=utc()))


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        smoke_worker()
    elif sys.argv[1:] == ["smoke"]:
        barrier()
        result = subprocess.run([sys.executable, "-u", __file__, "worker"],
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        cleanup = barrier()
        print("barrier", cleanup)
        result.check_returncode()
        save(CHECKS / "smoke.json", {**read(CHECKS / "smoke_worker.json"),
                                     "release": cleanup, "exit_code": result.returncode})
    else:
        raise ValueError(sys.argv[1:])
