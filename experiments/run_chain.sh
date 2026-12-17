#!/usr/bin/env bash
# After the first grid pass: re-run failed jobs (the grid is idempotent), the eta=0 follow-up,
# then FID / precision / recall for every run and the no-RL teacher sweep.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
until grep -q "grid done" results/logs_grid.txt 2>/dev/null; do sleep 30; done
ONLY_GPU=1 PARALLEL=3 bash experiments/run_grid.sh > results/logs_grid_pass2.txt 2>&1
bash experiments/run_eta0.sh > results/logs_eta0.txt 2>&1
cd experiments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python -u eval_fid.py runs ../results/runs > ../results/logs_fid_runs.txt 2>&1
CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python -u eval_fid.py sweep > ../results/logs_sweep.txt 2>&1
echo "chain done" >> ../results/logs_fid_runs.txt
