#!/usr/bin/env bash
# Step 1 of the final plan: CTM baselines. Safe to re-run: finished rows are skipped.
# Two GPUs: the conditional model on GPU 0 and the unconditional one on GPU 1. One GPU (Colab, L40S): one after the other.
#   bash experiments/run_ctm_step1.sh            # uses .venv/bin/python if it exists, otherwise python
#   PY=/path/to/python bash experiments/run_ctm_step1.sh
set -e
cd "$(dirname "$0")/.."
PY="${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p results_ctm/logs
GPUS=$("$PY" -c "import torch; print(torch.cuda.device_count())")
[ "$GPUS" -ge 1 ] || { echo "no CUDA GPU found"; exit 1; }

"$PY" experiments/download_ctm.py
"$PY" -c "import torchvision; torchvision.datasets.CIFAR10('data', train=True, download=True)"
"$PY" experiments/ctm_baselines.py check

run() {  # $1 = GPU, $2 = model
  echo "$(date +%H:%M) GPU $1: $2 started, log in results_ctm/logs/baselines_$2.log"
  CUDA_VISIBLE_DEVICES=$1 "$PY" -u experiments/ctm_baselines.py run --kind "$2" > "results_ctm/logs/baselines_$2.log" 2>&1 \
    || { echo "$2 FAILED, last lines of its log:"; tail -n 15 "results_ctm/logs/baselines_$2.log"; return 1; }
  echo "$(date +%H:%M) $2 done"
}

fail=0
if [ "$GPUS" -ge 2 ]; then
  # the first process to need them computes and caches the CIFAR-10 reference statistics; a second one starting at
  # the same time only repeats that work
  run 0 cond & a=$!
  run 1 uncond & b=$!
  wait $a || fail=1
  wait $b || fail=1
else
  run 0 cond || fail=1
  run 0 uncond || fail=1
fi
"$PY" experiments/ctm_baselines.py table
exit $fail
