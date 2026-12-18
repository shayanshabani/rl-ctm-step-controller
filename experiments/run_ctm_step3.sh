#!/usr/bin/env bash
# Step 3 of the final plan: LoRA fine-tuning of the CTM. Uses every visible GPU. Safe to re-run: finished runs are
# skipped, interrupted ones continue from their last checkpoint.
#   bash experiments/run_ctm_step3.sh pilot   # 4 short runs with seed 0, to see if it learns
#   bash experiments/run_ctm_step3.sh main    # 5 configurations, 3 seeds
# The defaults KIND=uncond and GAMMA=0.5 come from steps 1 and 2, LR=3e-4 from the pilot (docs/05, step 3).
# Optional: KIND, GAMMA, PROX (weight of the proximity term), LR, EPOCHS, SEEDS="0 1 2", EXTRA="--fp32".
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
MODE="${1:-}"
case "$MODE" in pilot|main) ;; *) echo "usage: bash $0 pilot|main"; exit 2 ;; esac
KIND="${KIND:-uncond}" GAMMA="${GAMMA:-0.5}" PROX="${PROX:-0.01}" LR="${LR:-3e-4}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=$("$PY" -c "import torch; print(torch.cuda.device_count())")
[ "$GPUS" -ge 1 ] || { echo "no CUDA GPU found"; exit 1; }
"$PY" experiments/download_ctm.py || exit 1

# every setting that changes the result is in the folder name, so different settings never mix
OUT="results_ctm/lora/${MODE}_${KIND}_g${GAMMA}_lr${LR}_p${PROX}"
if [ "$MODE" = pilot ]; then EPOCHS="${EPOCHS:-40}" SEEDS="${SEEDS:-0}"; else EPOCHS="${EPOCHS:-150}" SEEDS="${SEEDS:-0 1 2}"; fi
mkdir -p "$OUT/logs"

JOBS=("base terminal 0 0 0")  # name, reward, prox, seed, epochs
for s in $SEEDS; do
  # in this order each of two GPUs gets one dense run (slower) and one terminal run per seed
  JOBS+=("terminal terminal 0 $s $EPOCHS" "dense dense 0 $s $EPOCHS"
         "dense_prox dense $PROX $s $EPOCHS" "terminal_prox terminal $PROX $s $EPOCHS")
  # control: the same dense reward with the estimate that step 2 found unreliable
  [ "$MODE" = main ] && JOBS+=("dense_blurry dense_blurry 0 $s $EPOCHS")
done

worker() {  # $1 = GPU: takes every GPUS-th job
  local bad=0 i name reward prox seed epochs log
  for ((i = $1; i < ${#JOBS[@]}; i += GPUS)); do
    read -r name reward prox seed epochs <<< "${JOBS[i]}"
    log="$OUT/logs/${name}_s$seed.log"
    echo "$(date +%H:%M) GPU $1: $name seed $seed started, log in $log"
    # shellcheck disable=SC2086
    if CUDA_VISIBLE_DEVICES=$1 "$PY" -u experiments/train_lora.py train --out "$OUT" --kind "$KIND" --gamma "$GAMMA" \
        --lr "$LR" --name "$name" --reward "$reward" --prox "$prox" --seed "$seed" --epochs "$epochs" $EXTRA >> "$log" 2>&1
    then echo "$(date +%H:%M) GPU $1: $name seed $seed done"
    else echo "$name seed $seed FAILED, last lines of its log:"; tail -n 15 "$log"; bad=1; fi
  done
  return $bad
}

fail=0 pids=()
for ((g = 0; g < GPUS; g++)); do worker "$g" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
"$PY" experiments/train_lora.py table --out "$OUT" || fail=1
exit $fail
