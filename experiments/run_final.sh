#!/usr/bin/env bash
# Step 3d, the last run: the fitted dense reward, more seeds for the main comparison, and timing. One large GPU.
# Safe to re-run: finished training and evaluated snapshots are skipped, interrupted training continues.
#   bash experiments/run_final.sh all      # timing, then parts 1, 2 and 3
#   bash experiments/run_final.sh timing   # wall-clock cost of the reward model (needs an idle GPU, a few minutes)
#   bash experiments/run_final.sh 1        # dense_fit, seeds 0-2
#   bash experiments/run_final.sh 2        # terminal, dense and CoCA, seeds 1 and 2 (seed 0 is from run_frontier.sh)
#   bash experiments/run_final.sh 3        # blurry_fit, seeds 0-2
# Same settings and output folder as run_frontier.sh, so frontier.md and frontier.png cover both runs.
# SLOTS: jobs at the same time (default from free GPU memory: 3 from 30 GB). GPU=0: which GPU.
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
PART="${1:-}"
case "$PART" in all|timing|1|2|3) ;; *) echo "usage: bash $0 all|timing|1|2|3"; exit 2 ;; esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="${GPU:-0}"
"$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no CUDA GPU found')" || exit 1
FREE_GB=$("$PY" -c "import torch; print(int(torch.cuda.mem_get_info()[0] / 2**30))")
SLOTS="${SLOTS:-$([ "$FREE_GB" -ge 30 ] && echo 3 || echo 1)}"
echo "free GPU memory: $FREE_GB GB, so $SLOTS jobs at once"
"$PY" experiments/download_ctm.py || exit 1
"$PY" -c "import torchvision; torchvision.datasets.CIFAR10('data', train=True, download=True)" || exit 1
OUT=results_ctm/frontier
mkdir -p "$OUT/logs"
COMMON="--out $OUT --kind uncond --gamma 0.5 --lr 3e-4 --epochs 150 --snap_every 15 --prox 0"

jobs_run() {  # runs the commands in JOBS, SLOTS at a time; returns 1 if any failed
  local bad=0 i s pids=()
  slot() {
    local b=0 j name
    for ((j = $1; j < ${#JOBS[@]}; j += SLOTS)); do
      name="${JOBS[j]%%|*}"
      echo "$(date +%H:%M) $name started, log in $OUT/logs/$name.log"
      # shellcheck disable=SC2086
      if "$PY" -u ${JOBS[j]#*|} >> "$OUT/logs/$name.log" 2>&1; then echo "$(date +%H:%M) $name done"
      else echo "$name FAILED, last lines of its log:"; tail -n 15 "$OUT/logs/$name.log"; b=1; fi
    done
    return $b
  }
  for ((s = 0; s < SLOTS; s++)); do slot "$s" & pids+=($!); done
  for i in "${pids[@]}"; do wait "$i" || bad=1; done
  return $bad
}

fail=0
if { [ "$PART" = all ] && [ ! -f "$OUT/timing.md" ]; } || [ "$PART" = timing ]; then
  echo "$(date +%H:%M) timing started, log in $OUT/logs/timing.log"
  "$PY" -u experiments/time_costs.py --out "$OUT" >> "$OUT/logs/timing.log" 2>&1 \
    || { echo "timing FAILED, last lines of its log:"; tail -n 15 "$OUT/logs/timing.log"; fail=1; }
fi
for p in 1 2 3; do
  [ "$PART" = all ] || [ "$PART" = "$p" ] || continue
  echo "$(date +%H:%M) part $p started"
  case $p in
    1) RUNS="dense_fit:0 dense_fit:1 dense_fit:2" ;;
    2) RUNS="terminal:1 dense:1 coca:1 terminal:2 dense:2 coca:2" ;;
    3) RUNS="blurry_fit:0 blurry_fit:1 blurry_fit:2" ;;
  esac
  if [ ! -f "$OUT/base.json" ]; then
    "$PY" -u experiments/eval_frontier.py base --out "$OUT" >> "$OUT/logs/base.log" 2>&1 \
      || { echo "base FAILED, last lines of its log:"; tail -n 15 "$OUT/logs/base.log"; fail=1; }
  fi
  TRAIN=(); EVAL=()
  for r in $RUNS; do  # every run is named after its reward
    n="${r%%:*}"; s="${r##*:}"
    TRAIN+=("${n}_s$s|experiments/train_lora.py train $COMMON --name $n --reward $n --seed $s")
    EVAL+=("eval_${n}_s$s|experiments/eval_frontier.py run --dir $OUT/${n}_s$s")
  done
  JOBS=("${TRAIN[@]}"); jobs_run || fail=1
  JOBS=("${EVAL[@]}"); jobs_run || fail=1
  "$PY" experiments/eval_frontier.py table --out "$OUT" || fail=1
  echo "$(date +%H:%M) part $p finished"
done
[ $fail = 0 ] && echo "ALL GOOD" || echo "SOMETHING FAILED, see the messages above"
exit $fail
