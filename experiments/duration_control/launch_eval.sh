#!/usr/bin/env bash
# Exclusive to the assigned Vast instance. Keep telemetry separate from the writer.
set -euo pipefail
umask 077
cd /workspace/yue2-exp
gpu=GPU-89987bed-622e-7398-f765-332f4248bb66
s=$PWD/YuE/experiments/duration_control
py=$PWD/.venv/bin/python
d=/tmp/yue2-eval-67701528
out=$PWD/results_v1
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$gpu"
test -z "$(git -C YuE status --porcelain)"
test "$(git -C YuE branch --show-current)" = exp/duration-control-plan-lora
test "$(git -C YuE rev-parse HEAD)" = "$1"
test ! -e "$out"
for session in yue2_eval yue2_eval_watch yue2_eval_prep yue2_train; do
    if tmux has-session -t "=$session" 2>/dev/null; then exit 1; fi
done
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
for i in 1 2 3; do
    test -s "checkpoints/plan_lora_qq2610_v1/best-epoch$i/adapter_model.safetensors"
done
"$py" - "$d" <<'PY'
import json,sys
from pathlib import Path
def test(name):
    return json.loads((Path(sys.argv[1]) / name).read_text().splitlines()[-1])
a,b = test("text.log"),test("cuda.log")
assert a["section_bpe_cases"] and a["budget_bpe_cases"] and a["qq_roundtrip"]
assert b["t0_plan_ids_equal"] and b["disabled_max_abs_diff"] == 0
assert b["t2"]["valid"] and b["t2"]["end_reason"] == "aligned_abc_end"
PY
mkdir "$out" "$d/watch"
ln -s "$out/eval_status.json" "$d/watch/status.json"
tmux new-session -d -s yue2_eval_watch -c "$d/watch" \
    "umask 077; exec $py -u $s/watch_plan.py $gpu --hours 24 >>monitor.log 2>&1"
for i in {1..30}; do test -s "$d/watch/gpu.json" && break; sleep .2; done
"$py" - "$d/watch/gpu.json" "$gpu" <<'PY'
import sys,json,time
d=json.load(open(sys.argv[1]))
assert d["gpu"] == sys.argv[2] and time.time()-d["t"] < 12 and d["util"] is not None
PY
tmux new-session -d -s yue2_eval -c "$PWD" \
    "umask 077; exec env PYTHONPATH=$PWD/YuE/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/workspace/hf_cache OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $py -u $s/eval_duration.py >>$out/eval.log 2>&1"
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command}'
