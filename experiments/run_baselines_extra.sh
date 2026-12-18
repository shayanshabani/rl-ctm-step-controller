#!/usr/bin/env bash
# Extra baselines for step 3, in order of priority. Needs one large GPU. Safe to re-run: finished work is skipped,
# interrupted training continues from its last checkpoint.
#   bash experiments/run_baselines_extra.sh all          # parts 1, 2 and 3, one after the other
#   bash experiments/run_baselines_extra.sh references   # part 1: best-of-N and the conditional ceiling (no training)
#   bash experiments/run_baselines_extra.sh coca         # part 2: CoCA advantages (authors' formula), 3 seeds
#   bash experiments/run_baselines_extra.sh refl         # part 3: reward-gradient fine-tuning, 2 learning rates x 3 seeds
# SLOTS: training runs at the same time on the GPU in part 2 (~8 GB each); REFL_SLOTS: the same in part 3 (~27 GB
# each). By default both follow the free GPU memory: 48 GB (L40S) gives SLOTS=3 REFL_SLOTS=1, 96 GB gives 3 and 2.
# Out of memory: SLOTS=1 REFL_SLOTS=1. GPU=0 (default): which GPU.
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
PART="${1:-}"
case "$PART" in all|references|coca|refl) ;; *) echo "usage: bash $0 all|references|coca|refl"; exit 2 ;; esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="${GPU:-0}"
"$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no CUDA GPU found')" || exit 1
FREE_GB=$("$PY" -c "import torch; print(int(torch.cuda.mem_get_info()[0] / 2**30))")
SLOTS="${SLOTS:-$([ "$FREE_GB" -ge 30 ] && echo 3 || echo 1)}"
REFL_SLOTS="${REFL_SLOTS:-$([ "$FREE_GB" -ge 64 ] && echo 2 || echo 1)}"
echo "free GPU memory: $FREE_GB GB, so $SLOTS training runs at once in part 2 and $REFL_SLOTS in part 3"
[ "$FREE_GB" -ge 30 ] || echo "WARNING: less than 30 GB free; part 3 needs ~27 GB per run and may run out of memory"
"$PY" experiments/download_ctm.py || exit 1
"$PY" -c "import torchvision; torchvision.datasets.CIFAR10('data', train=True, download=True)" || exit 1
OUT=results_ctm/baselines_extra
mkdir -p "$OUT/logs"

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
if [ "$PART" = all ] || [ "$PART" = references ]; then
  echo "$(date +%H:%M) part 1: references started, log in $OUT/logs/references.log"
  if "$PY" -u experiments/reference_baselines.py run >> "$OUT/logs/references.log" 2>&1; then
    "$PY" experiments/reference_baselines.py table
  else echo "references FAILED, last lines of its log:"; tail -n 15 "$OUT/logs/references.log"; fail=1; fi
fi
if [ "$PART" = all ] || [ "$PART" = coca ]; then
  JOBS=()
  for s in 0 1 2; do
    JOBS+=("coca_s$s|experiments/train_lora.py train --out $OUT/coca --kind uncond --gamma 0.5 --lr 3e-4 --prox 0 --name coca --reward coca --seed $s")
  done
  jobs_run || fail=1
  "$PY" experiments/train_lora.py table --out "$OUT/coca" || fail=1
fi
if [ "$PART" = all ] || [ "$PART" = refl ]; then
  JOBS=()
  for s in 0 1 2; do
    for lr in 1e-4 3e-5; do
      JOBS+=("refl_lr${lr}_s$s|experiments/train_refl.py train --out $OUT/refl --name refl_lr$lr --lr $lr --seed $s")
    done
  done
  SLOTS=$REFL_SLOTS jobs_run || fail=1
  "$PY" experiments/train_lora.py table --out "$OUT/refl" || fail=1
fi
exit $fail
