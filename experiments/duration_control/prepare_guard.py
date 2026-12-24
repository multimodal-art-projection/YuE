"""Preemptible single-GPU protection during active preparation only."""

import json
import os
import time
from pathlib import Path

import pynvml as nv
import torch

uuid = os.environ["CUDA_VISIBLE_DEVICES"]
nv.nvmlInit()
device = nv.nvmlDeviceGetHandleByUUID(uuid)
stop = Path("stop_prep")
deadline = time.monotonic() + 12 * 60
print("prep protection only", os.getpid(), uuid, flush=True)
while not stop.exists() and time.monotonic() < deadline:
    telemetry = json.loads(Path("gpu.json").read_text())
    if telemetry["gpu"] != uuid or telemetry["util"] is None or time.time() - telemetry["t"] > 12:
        break
    if any(p.pid != os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(device)):
        break
    if not torch.cuda.is_initialized():
        a = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(a)
    start = time.monotonic()
    while time.monotonic() - start < 0.055:
        for _ in range(8):
            torch.mm(a, a, out=out)
        torch.cuda.synchronize()
    time.sleep(0.045)
print("prep protection stopped", flush=True)
