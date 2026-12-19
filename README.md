# RL-CTM: Reinforcement Fine-Tuning of Consistency Trajectory Models via Dense Process Rewards

CS585 Deep Generative Networks, term project. We fine-tune a pretrained Consistency Trajectory Model (CTM) on CIFAR-10 with
PPO and LoRA, and study when a reward for every sampling step (dense) helps compared with a reward for the final image only
(terminal). Code in PyTorch.

## Setup

Linux, an NVIDIA GPU and Python 3.12. Run everything from the repository root.

```bash
python3.12 -m venv .venv
# install torch==2.15.0 and torchvision==0.29.2 for your CUDA version (pytorch.org), then:
.venv/bin/pip install -r requirements.txt
```

The scripts download the CTM checkpoints, CIFAR-10 and the two classifiers. Every script can be stopped and started again.

## Reproduce the results

| Result | Command | GPU time (measured unless marked) |
|---|---|---|
| CTM baselines, compared with the authors' FIDs | `bash experiments/run_ctm_step1.sh` | 52 min, 2 × RTX 2080 Ti |
| Reliability of the intermediate predictions | `bash experiments/run_ctm_step2.sh` | 9 min, RTX 2080 Ti |
| Main fine-tuning comparison, 3 seeds | `bash experiments/run_ctm_step3.sh main` | 6.6 h, 2 × RTX 2080 Ti |
| Best-of-N, CoCA and reward-gradient baselines | `bash experiments/run_baselines_extra.sh all` | ~4 h (estimate), L40S |
| Quality at equal reward | `bash experiments/run_frontier.sh all` | 4 h, L40S |
| Fitted dense reward, more seeds, timing | `bash experiments/run_final.sh all` | ~5.5 h (estimate), L40S |
| Tables and figures of the report (CPU) | `python experiments/report_tables.py` | seconds |

## Where things are

| Path | Contents |
|---|---|
| `experiments/ctm_backend.py`, `ctm_lora.py` | CTM wrapper and LoRA adapters |
| `experiments/train_lora.py` | PPO fine-tuning with all rewards (terminal, dense, fitted, CoCA) |
| `experiments/train_refl.py`, `reference_baselines.py` | The other baselines |
| `experiments/eval_frontier.py` | Evaluation along training, at equal reward |
| `step-*/` | Results as returned by the GPU servers |
| `report/` | The final report (LaTeX) |
| `docs/05_final_plan_and_runbook.md` | Plan, results and decisions |
| `README_TEAM.md`, `results_edm/`, `results/` | The midterm stage: a step-size controller on EDM |
| `third_party/` | The CTM and EDM authors' network code, with their licences |
