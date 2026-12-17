#!/bin/bash
# Classifier swap (ViT reward, ResNet judge): terminal reward, learned Δt, 3 seeds × η ∈ {0.03, 0.1}, plus the fixed
# schedules scored the same way. Two jobs per GPU.
#   nohup bash experiments/run_swap.sh > results_edm/logs/swap.log 2>&1 &
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/experiments"
PY="$ROOT/.venv/bin/python"
LOG="$ROOT/results_edm/logs"
QUEUE="$LOG/swap_queue.txt"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="$PY -u train_rl.py --backend edm_cond --control_omega 0 --reward terminal --epochs 150 --swap_clf --out $ROOT/results_edm/runs"
{
  echo "swap_baselines|$PY -u edm_swap_baselines.py"
  for s in 0 1 2; do
    for e in 1e-1 3e-2; do
      echo "ES_T_eta${e}_s$s|$B --name ES_T_eta$e --eta $e --seed $s"
    done
  done
} > "$QUEUE"

worker() {  # $1 = GPU
  while true; do
    line=$(flock "$QUEUE.lock" bash -c "head -n1 '$QUEUE'; sed -i '1d' '$QUEUE'")
    [ -z "$line" ] && break
    name=${line%%|*}; cmd=${line#*|}
    echo "$(date +%H:%M) GPU$1 start $name"
    CUDA_VISIBLE_DEVICES=$1 bash -c "$cmd" > "$LOG/$name.log" 2>&1 || echo "$(date +%H:%M) $name FAILED"
    echo "$(date +%H:%M) GPU$1 done  $name"
  done
}
worker 0 & worker 0 & worker 1 & worker 1 &
wait
CUDA_VISIBLE_DEVICES=1 $PY -u eval_fid.py runs "$ROOT/results_edm/runs" || echo "fid failed"
echo "swap done"
