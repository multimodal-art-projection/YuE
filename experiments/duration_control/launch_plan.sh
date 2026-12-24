#!/usr/bin/env bash
# Single writer on the assigned machine. The guard must be gone before CUDA init.
set -euo pipefail
umask 077
cd /workspace/yue2-exp
run=plan_lora_qq2610_v1
d=$PWD/runs/$run
s=$PWD/YuE/experiments/duration_control
py=$PWD/.venv/bin/python
gpu=GPU-89987bed-622e-7398-f765-332f4248bb66
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$gpu"
test -s data_prep/dataset_qq_v1/tokenized/summary.json
test ! -e "$d/results.json"
test ! -e "checkpoints/$run"
if tmux has-session -t '=yue2_train' 2>/dev/null; then exit 1; fi
tmux has-session -t '=yue2_plan_monitor'
"$py" -c 'import sys,json,time; d=json.load(open(sys.argv[1])); assert d["gpu"]==sys.argv[2] and time.time()-d["t"] < 12 and d["util"] is not None' "$d/gpu.json" "$gpu"
touch "$d/stop_prep"
for _ in {1..50}; do
    tmux has-session -t '=yue2_plan_prep' 2>/dev/null || break
    sleep .2
done
if tmux has-session -t '=yue2_plan_prep' 2>/dev/null; then exit 1; fi
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s yue2_train -c "$PWD" \
  "umask 077; exec env CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$PWD/YuE/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/workspace/hf_cache PYTORCH_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $py -u $s/train_plan_lora.py >>$d/train.log 2>&1"
