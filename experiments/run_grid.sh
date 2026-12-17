#!/usr/bin/env bash
# Full midterm grid: teacher + 2x3 ablation (3 seeds).
# Run from anywhere:  bash experiments/run_grid.sh   (PARALLEL=6 jobs, alternating GPU 0/1)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/experiments"
PY="$ROOT/.venv/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--epochs ${EPOCHS:-300} --base_ckpt $ROOT/results/base_unet32_eps_25k.pt --out $ROOT/results/runs"
mkdir -p "$ROOT/results/runs" "$ROOT/results/logs"

jobs=("T_s0 --name T --seed 0 --epochs 0")
for s in 0 1 2; do
  jobs+=("S_T_s$s  --name S_T  --control_dt 0 --control_omega 1 --reward terminal --seed $s")
  jobs+=("S_D_s$s  --name S_D  --control_dt 0 --control_omega 1 --reward dense    --seed $s")
  jobs+=("A_T_s$s  --name A_T  --control_dt 1 --control_omega 0 --reward terminal --seed $s")
  jobs+=("A_D_s$s  --name A_D  --control_dt 1 --control_omega 0 --reward dense    --seed $s")
  jobs+=("AS_T_s$s --name AS_T --control_dt 1 --control_omega 1 --reward terminal --seed $s")
  jobs+=("AS_D_s$s --name AS_D --control_dt 1 --control_omega 1 --reward dense    --seed $s")
done

i=0
for j in "${jobs[@]}"; do
  tag=${j%% *}; args=${j#* }
  echo "CUDA_VISIBLE_DEVICES=${ONLY_GPU:-$(( i % 2 ))} $PY -u train_rl.py $COMMON $args > $ROOT/results/logs/$tag.log 2>&1"
  i=$((i + 1))
done | xargs -P "${PARALLEL:-5}" -I{} bash -c "{}" || echo "some jobs failed (see results/logs); re-run to retry"
echo "grid done"
