#!/usr/bin/env bash
# Step 2 of the final plan: RQ1 on CTM (reward reliability). Needs one GPU. Safe to re-run: finished parts are skipped.
#   bash experiments/run_ctm_step2.sh            # GPU=1 bash ... to use the second GPU
set -e
set -o pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="${GPU:-0}"
mkdir -p results_ctm/logs
"$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no CUDA GPU found')"
"$PY" experiments/download_ctm.py
"$PY" -u experiments/ctm_reliability.py run 2>&1 | tee -a results_ctm/logs/reliability.log
"$PY" experiments/ctm_reliability.py report
