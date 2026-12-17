#!/usr/bin/env bash
# Follow-up experiments after the midterm grid. Idempotent: finished runs are skipped.
#   exp 3: dense reward on a 4-jump look-ahead image instead of x̂₀ (EAL_D), eta in {0.03, 0.1, 0.15}, 3 seeds
#   exp 2: 37-level grid (contains the 10-level one), terminal reward (EF_T), eta in {0.01, 0.03, 0.1}, 2 seeds,
#          plus the fine-grid fixed baselines (edm_fine_baselines.py)
# Four workers (two per GPU) take jobs from one queue. WAIT_PID: a process the last GPU-1 worker waits for first.
#   bash experiments/run_followup.sh
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/experiments"
PY="$ROOT/.venv/bin/python"
LOG="$ROOT/results_edm/logs"
mkdir -p "$LOG" "$ROOT/results_edm/runs_fine"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="--backend edm_cond --control_omega 0 --epochs ${EPOCHS:-150}"
L="$C --out $ROOT/results_edm/runs --reward dense --lookahead 4"
F="env RLCTM_LEVELS=37 $PY -u train_rl.py $C --out $ROOT/results_edm/runs_fine --reward terminal"

QUEUE="$LOG/followup_queue.txt"
{
  for s in 0 1 2; do
    for e in 1e-1 1.5e-1 3e-2; do
      echo "EAL_D_eta${e}_s$s|$PY -u train_rl.py $L --name EAL_D_eta$e --eta $e --seed $s"
      [ $s -lt 2 ] && [ $e != 1.5e-1 ] && echo "EF_T_eta${e}_s$s|$F --name EF_T_eta$e --eta $e --seed $s"
    done
    [ $s -lt 2 ] && echo "EF_T_eta1e-2_s$s|$F --name EF_T_eta1e-2 --eta 1e-2 --seed $s"
    [ $s = 0 ] && echo "fine_baselines|env RLCTM_LEVELS=37 $PY -u edm_fine_baselines.py"
  done
} > "$QUEUE"

worker() {  # $1 = GPU, $2 = pid to wait for (optional)
  [ -n "$2" ] && while kill -0 "$2" 2>/dev/null; do sleep 30; done
  while true; do
    line=$(flock "$QUEUE.lock" bash -c "head -n1 '$QUEUE'; sed -i '1d' '$QUEUE'")
    [ -z "$line" ] && break
    name=${line%%|*}; cmd=${line#*|}
    echo "$(date +%H:%M) GPU$1 start $name"
    CUDA_VISIBLE_DEVICES=$1 bash -c "$cmd" > "$LOG/$name.log" 2>&1 || echo "$(date +%H:%M) $name FAILED"
    echo "$(date +%H:%M) GPU$1 done  $name"
  done
}
worker 0 & worker 0 & worker 1 & worker 1 "$WAIT_PID" &
wait
echo "training done"
CUDA_VISIBLE_DEVICES=1 $PY -u eval_fid.py runs "$ROOT/results_edm/runs" || echo "fid failed"
CUDA_VISIBLE_DEVICES=1 $PY -u eval_fid.py runs "$ROOT/results_edm/runs_fine" || echo "fid failed"
echo "follow-up done"
