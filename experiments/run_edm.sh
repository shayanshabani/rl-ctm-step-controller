#!/usr/bin/env bash
# RL controller on the pretrained EDM CIFAR-10 networks (edm_backend.py). 3 seeds per configuration.
#   conditional model (target class = class label):
#     Δt only        × {terminal, dense} × eta in {0.15, 0.1, 0.03, 0.01}
#     Δt + γ         × {terminal, dense} × eta 0.03
#     γ only (Δt=4)  × {terminal, dense}
#   unconditional model (target class from the classifier only), Δt + γ × {terminal, dense}, eta 0.01
#   plus the no-RL fixed schedule Δt = 4, 4, 2 on both models (ET, UT)
# Then FID for every run and the summary. Idempotent: finished runs are skipped.
#   bash experiments/run_edm.sh
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/experiments"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/results_edm/runs"
COMMON="--epochs ${EPOCHS:-150} --out $OUT"
mkdir -p "$ROOT/results_edm/logs"

C="--backend edm_cond"
U="--backend edm_uncond"
jobs=()
for s in 0 1 2; do
  for r in T D; do
    rw=$([ $r = T ] && echo terminal || echo dense)
    for e in 3e-2 1e-1 1e-2 1.5e-1; do jobs+=("EA_${r}_eta${e} $C --control_dt 1 --control_omega 0 --reward $rw --eta $e --seed $s"); done
    jobs+=("EAG_${r}_eta3e-2 $C --control_dt 1 --control_omega 1 --reward $rw --eta 3e-2 --seed $s")
    jobs+=("EG_${r} $C --control_dt 0 --control_omega 1 --reward $rw --eta 3e-2 --seed $s")
    jobs+=("UAG_${r}_eta1e-2 $U --control_dt 1 --control_omega 1 --reward $rw --eta 1e-2 --seed $s")
  done
done
jobs+=("ET $C --epochs 0 --seed 0")
jobs+=("UT $U --epochs 0 --seed 0")

i=0
for j in "${jobs[@]}"; do
  name=${j%% *}; args=${j#* }; seed=${j##* }
  echo "CUDA_VISIBLE_DEVICES=$(( i % 2 )) $PY -u train_rl.py $COMMON --name $name $args > $ROOT/results_edm/logs/${name}_s${seed}.log 2>&1"
  i=$((i + 1))
done | xargs -P "${PARALLEL:-3}" -I{} bash -c "{}" || echo "some jobs failed (see results_edm/logs); re-run to retry"
echo "training done"

CUDA_VISIBLE_DEVICES=1 $PY -u eval_fid.py runs "$OUT" || echo "fid failed"
echo "edm grid done"
