#!/usr/bin/env bash
# Step 3c: reward against FID along training, so that methods are compared at equal reward. Needs one large GPU.
# Safe to re-run: finished training and evaluated snapshots are skipped, interrupted training continues.
#   bash experiments/run_frontier.sh all     # parts 1, 2 and 3, one after the other
#   bash experiments/run_frontier.sh 1       # original CTM; terminal, dense and CoCA (PPO), then their snapshots
#   bash experiments/run_frontier.sh 2       # reward gradients (ReFL) at 2 learning rates, then their snapshots
#   bash experiments/run_frontier.sh 3       # dense_prox, terminal_prox and dense_blurry, then their snapshots
# Every part ends with results_ctm/frontier/frontier.md and frontier.png over everything finished so far.
# SEEDS="0" (default): which seeds; SEEDS="1" afterwards adds a second seed. SLOTS: PPO trainings and evaluations at
# the same time (default from free GPU memory: 3 from 30 GB). ReFL always trains alone (~27 GB). GPU=0: which GPU.
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
PART="${1:-}"
case "$PART" in all|1|2|3) ;; *) echo "usage: bash $0 all|1|2|3"; exit 2 ;; esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="${GPU:-0}"
"$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no CUDA GPU found')" || exit 1
FREE_GB=$("$PY" -c "import torch; print(int(torch.cuda.mem_get_info()[0] / 2**30))")
SLOTS="${SLOTS:-$([ "$FREE_GB" -ge 30 ] && echo 3 || echo 1)}"
SEEDS="${SEEDS:-0}"
echo "free GPU memory: $FREE_GB GB, so $SLOTS jobs at once; seeds: $SEEDS"
[ "$FREE_GB" -ge 30 ] || echo "WARNING: less than 30 GB free; part 2 needs ~27 GB and may run out of memory"
"$PY" experiments/download_ctm.py || exit 1
"$PY" -c "import torchvision; torchvision.datasets.CIFAR10('data', train=True, download=True)" || exit 1
OUT=results_ctm/frontier
mkdir -p "$OUT/logs"
COMMON="--out $OUT --kind uncond --gamma 0.5 --lr 3e-4 --epochs 150 --snap_every 15"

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

ppo() {  # name, then train_lora.py options
  local name=$1; shift
  for s in $SEEDS; do TRAIN+=("${name}_s$s|experiments/train_lora.py train $COMMON --name $name $* --seed $s"); done
  for s in $SEEDS; do EVAL+=("eval_${name}_s$s|experiments/eval_frontier.py run --dir $OUT/${name}_s$s"); done
}

fail=0
for p in 1 2 3; do
  [ "$PART" = all ] || [ "$PART" = "$p" ] || continue
  echo "$(date +%H:%M) part $p started"
  TRAIN=(); EVAL=()
  if [ "$p" = 1 ]; then
    echo "$(date +%H:%M) original CTM, log in $OUT/logs/base.log"
    "$PY" -u experiments/eval_frontier.py base --out "$OUT" >> "$OUT/logs/base.log" 2>&1 \
      || { echo "base FAILED, last lines of its log:"; tail -n 15 "$OUT/logs/base.log"; fail=1; }
    ppo terminal --reward terminal --prox 0
    ppo dense --reward dense --prox 0
    ppo coca --reward coca --prox 0
  elif [ "$p" = 3 ]; then
    ppo dense_prox --reward dense --prox 0.01
    ppo terminal_prox --reward terminal --prox 0.01
    ppo dense_blurry --reward dense_blurry --prox 0
  fi
  if [ "$p" = 2 ]; then
    for s in $SEEDS; do
      for lr in 3e-5 1e-5; do
        TRAIN+=("refl_lr${lr}_s$s|experiments/train_refl.py train --out $OUT --name refl_lr$lr --lr $lr --seed $s --epochs 150 --snap_every 10")
        EVAL+=("eval_refl_lr${lr}_s$s|experiments/eval_frontier.py run --dir $OUT/refl_lr${lr}_s$s")
      done
    done
    JOBS=("${TRAIN[@]}"); SLOTS=1 jobs_run || fail=1
  else
    JOBS=("${TRAIN[@]}"); jobs_run || fail=1
  fi
  JOBS=("${EVAL[@]}"); jobs_run || fail=1
  "$PY" experiments/eval_frontier.py table --out "$OUT" || fail=1
  echo "$(date +%H:%M) part $p finished"
done
exit $fail
