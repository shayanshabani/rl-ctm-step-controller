# RL-CTM: midterm state (frozen)

## Start here
- `presentation/RL-CTM_midterm.pdf`: the deck, 27 slides (23 for the talk, then 4 backup slides).
- `presentation/presenter_script.pdf`: what to say on each slide, about 24 minutes, plus a 15-minute version.
- `docs/04_edm_stage.md`: all results, the setup and how to reproduce them (§6).
- `CS585_Project_Proposal_team1.pdf`: the proposal.

## Folders
| Folder | Contents |
|---|---|
| `presentation/` | `build_deck.py` builds the `.pptx` and the presenter script. `eq/` holds the rendered equations. |
| `docs/` | 01 project understanding, 02 roadmap, 03 results on our first testbed, 04 the EDM stage (main results). |
| `experiments/` | All code: `train_rl.py` (PPO controller), `edm_backend.py` (EDM sampler), the `edm_*.py` analyses, and the `run_*.sh` queues. |
| `results_edm/` | Main results: summary JSON/CSV, figures, logs, and one folder per RL run in `runs/` and `runs_fine/` (config, training log, evaluation, FID, sample grid, `policy.pt`). |
| `results/` | Results on our first testbed (small U-Net, `base_unet32_eps_25k.pt`), same layout. |
| `third_party/edm/` | NVlabs/edm code, needed to load the EDM checkpoints. |

The large sample tensors (`final_samples.pt`) are left out. Re-running the final evaluation of a run recreates them.

## Not included (download separately)
- EDM checkpoints into `pretrained/` (213 MB each):
  - https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-cond-vp.pkl
  - https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-uncond-vp.pkl
- CIFAR-10 into `data/`, with `torchvision.datasets.CIFAR10("data", download=True)`.
- The classifiers (ResNet-18 reward, ViT-B/16 judge) download from the Hugging Face Hub on first use.

## Setup
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
Then follow `docs/04_edm_stage.md` §6. Tested on 2× RTX 2080 Ti. Keep at most 2 EDM jobs per GPU and set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
