#!/usr/bin/env bash
# Step-cost study: eta = 0 for all four adaptive configs, and eta in {0.001, 0.003} for the Δt-only
# configs, 3 seeds each (eta = 0.01 comes from run_grid.sh). Then FID for every new run and the summary.
# Idempotent: finished runs are skipped.   bash experiments/run_eta_sweep.sh
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/experiments"
PY="$ROOT/.venv/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--epochs ${EPOCHS:-300} --base_ckpt $ROOT/results/base_unet32_eps_25k.pt --out $ROOT/results/runs"
mkdir -p "$ROOT/results/logs"

A_T="--control_dt 1 --control_omega 0 --reward terminal"
A_D="--control_dt 1 --control_omega 0 --reward dense"
AS_T="--control_dt 1 --control_omega 1 --reward terminal"
AS_D="--control_dt 1 --control_omega 1 --reward dense"
jobs=()
for s in 0 1 2; do
  for c in A_T A_D AS_T AS_D; do jobs+=("${c}_eta0 --eta 0 ${!c} --seed $s"); done
  for e in 1e-3 3e-3; do
    for c in A_T A_D; do jobs+=("${c}_eta${e} --eta $e ${!c} --seed $s"); done
  done
done

i=0
for j in "${jobs[@]}"; do
  name=${j%% *}; args=${j#* }; seed=${j##* }
  echo "CUDA_VISIBLE_DEVICES=$(( i % 2 )) $PY -u train_rl.py $COMMON --name $name $args > $ROOT/results/logs/${name}_s${seed}.log 2>&1"
  i=$((i + 1))
done | xargs -P "${PARALLEL:-6}" -I{} bash -c "{}" || echo "some jobs failed (see results/logs); re-run to retry"
echo "training done"

CUDA_VISIBLE_DEVICES=1 $PY -u eval_fid.py runs "$ROOT/results/runs" || echo "fid failed"
cd "$ROOT" && $PY experiments/make_figures.py > /dev/null || echo "make_figures failed"
echo "eta sweep done"
