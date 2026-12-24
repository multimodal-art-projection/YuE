#!/usr/bin/env bash
# Remote entry, after gate receipts and identical commits are in place.
set -euo pipefail
umask 077
cd /workspace/yue2-exp
revision=$1
base=$PWD/YuE/experiments/duration_control/r3
py=$PWD/.venv/bin/python
out=$PWD/r3
gpu=GPU-89987bed-622e-7398-f765-332f4248bb66
test "$(hostname)" = b698b8d5faa7
test "$(id -un)" = root
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$gpu"
test "$(git -C YuE rev-parse HEAD)" = "$revision"
test "$(git -C YuE branch --show-current)" = exp/duration-control-plan-lora
test -z "$(git -C YuE status --porcelain -- experiments/duration_control/r3)"
test ! -e "$out/status.json"
test ! -e "$out/data"
test ! -e "$out/checkpoints"
test ! -e "$out/pipeline.log"
test -L "$out/preflight/status.json"
tmux has-session -t '=yue2_r3_watch'
if tmux has-session -t '=yue2_r3' 2>/dev/null; then exit 1; fi
for file in text parity smoke reuse; do test -s "$out/preflight/$file.json"; done
if tmux has-session -t '=yue2_r3_assembly' 2>/dev/null; then
    pid=$(tmux display-message -p -t '=yue2_r3_assembly:' '#{pane_pid}')
    test "$(readlink -f /proc/"$pid"/cwd)" = "$out/preflight/assembly"
    grep -q 'duration_control/prepare_guard.py' "/proc/$pid/cmdline"
    touch "$out/preflight/assembly/stop_prep"
    for i in {1..50}; do
        tmux has-session -t '=yue2_r3_assembly' 2>/dev/null || break
        sleep .2
    done
    if tmux has-session -t '=yue2_r3_assembly' 2>/dev/null; then exit 1; fi
fi
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
tmux new-session -d -s yue2_r3 -c "$PWD" \
    "umask 077; exec env CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/YuE/src HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 $py -u $base/r3_pipeline.py $revision >>$out/pipeline.log 2>&1"
for i in {1..40}; do
    test -s "$out/status.json" && break
    sleep .25
done
test -s "$out/status.json"
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command}'
cat "$out/status.json"
