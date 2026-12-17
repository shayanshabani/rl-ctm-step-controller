#!/usr/bin/env bash
# Follow-up: same configs with no step cost (eta = 0), seed 0. Waits for the main grid to finish.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/experiments"
PY="$ROOT/.venv/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--epochs ${EPOCHS:-300} --eta 0 --base_ckpt $ROOT/results/base_unet32_eps_25k.pt --out $ROOT/results/runs"
i=0
for j in "A_T --control_dt 1 --control_omega 0 --reward terminal" "A_D --control_dt 1 --control_omega 0 --reward dense" \
         "AS_T --control_dt 1 --control_omega 1 --reward terminal" "AS_D --control_dt 1 --control_omega 1 --reward dense"; do
  name=${j%% *}; args=${j#* }
  echo "CUDA_VISIBLE_DEVICES=$(( i % 2 )) $PY -u train_rl.py $COMMON --name ${name}_eta0 $args --seed 0 > $ROOT/results/logs/${name}_eta0_s0.log 2>&1"
  i=$((i + 1))
done | xargs -P 4 -I{} bash -c "{}" || echo "some jobs failed"
echo "eta0 done"
