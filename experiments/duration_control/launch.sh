#!/usr/bin/env bash
# From the experiment checkout on 67701528. tmux gets explicit values even when
# its server predates this SSH login.
set -euo pipefail
umask 077
cd /workspace/yue2-exp
root="$PWD/data_prep"
scripts="$PWD/YuE/experiments/duration_control"
gpu=GPU-89987bed-622e-7398-f765-332f4248bb66
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$gpu"
test ! -e "$root/DONE.json"
! tmux has-session -t '=yue2_prep_guard' 2>/dev/null || exit 1
! tmux has-session -t '=yue2_data_prep' 2>/dev/null || exit 1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
py="$PWD/.venv/bin/python"
if ! tmux has-session -t '=yue2_telemetry' 2>/dev/null; then
  tmux new-session -d -s yue2_telemetry -c "$root" "exec $py $scripts/watch_gpu.py $gpu >>monitor.log 2>&1"
  sleep 1
fi
"$py" -c 'import json,time; assert time.time()-json.load(open("data_prep/gpu.json"))["t"]<5'
tmux new-session -d -s yue2_data_prep -c "$root" \
  "umask 077; exec env CUDA_VISIBLE_DEVICES=$gpu HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$root/sheet_deps OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $py -u $scripts/run_phase2a_pipeline.py >>pipeline.log 2>&1"
