# 05 — Final plan and runbook

**Deadline: report due 25 December 2026. Experiments freeze on 23 December.**

This file says what each of us runs, in order. Update the status table when something finishes.

**Running the GPU experiments? Steps 1, 2 and the step 3 pilot are done. Now follow `RUN_STEP_3_MAIN.md` in the root
folder, and stop after it.**

| # | Step | GPU time (2 × 2080 Ti, estimate) | Target date | Status |
|---|---|---|---|---|
| 1 | CTM baselines at 1, 2, 4, 8 calls | 52 min (measured) | 18 Dec | **done 17 Dec** |
| 2 | RQ1 on CTM: is its x̂₀ informative early? | 9 min (measured, one GPU) | 18 Dec | **done 17 Dec** |
| 3 | LoRA fine-tuning of the CTM: dense vs terminal reward, with and without a proximity term, 3 seeds | pilots 35 min each (measured) + ~7 h main | 18–21 Dec | **pilot done 18 Dec; main ready to run** |
| 4 | Small step-size controller check on CTM | ~1–3 h | 20–21 Dec | code not written yet |
| 5 | Final evaluation of every model we report | ~2 h | 23 Dec | code not written yet |
| 6 | Fix the 8-call baseline on the 37-level EDM grid | ~0.5 h | any free GPU | code not written yet |
| 7 | Report | none | starts now, done 24 Dec | not started |

---

## Rules for everyone

* Run the commands from the repository root.
* Never commit `pretrained/`, `data/` or `final_samples.pt`. They are in `.gitignore`.
* Send back the small result files: JSON, CSV, MD, PNG, logs.
* If a check fails, stop and post the full output. Do not work around it.
* Take every runtime number in the report from the same GPU type.

## One-time setup (each GPU machine)

```bash
git clone git@github.com:shayanshabani/rl-ctm-step-controller.git && cd rl-ctm-step-controller   # or: git pull
python3.12 -m venv .venv
# install torch + torchvision for your CUDA version first (pytorch.org), then:
.venv/bin/pip install -r requirements.txt
```

* Colab: skip the venv and run `pip install torch-fidelity timm`. The step 1 script falls back to plain `python`.
* Disk: about 2 GB for the checkpoints, CIFAR-10 and the classifiers.

---

## Step 1 — CTM baselines (done)

**Goal:** a working CTM, checked against the authors' own numbers, plus the baselines promised in the proposal.

```bash
bash experiments/run_ctm_step1.sh
```

It does the following, and can be stopped and restarted at any time:
1. downloads the two CTM checkpoints (230 MB each) and verifies their checksums;
2. downloads CIFAR-10;
3. runs a 1–2 minute check, and stops if it fails;
4. computes FID-50k, precision/recall and time for the conditional and unconditional model (in parallel on two GPUs,
   one after the other on one GPU, about 1.5 h);
5. writes `results_ctm/baselines.md`.

Follow the progress with `tail -f results_ctm/logs/baselines_cond.log`.

**It worked if** the FIDs are within 0.15 of these values. The authors logged them while training exactly these two files:

| Model | 1 call | 2 calls | 4 calls | 18 calls |
|---|---|---|---|---|
| conditional | 1.73 | 1.62 | not logged | 2.12 |
| unconditional | 1.94 | 1.88 | 1.86 | 2.37 |

The table marks any row that does not match. Optional extra check: `--nfe 18` with `ctm_baselines.py run`, about 25 min
per model.

**If something goes wrong**

| Problem | What to do |
|---|---|
| Wrong checksum | Google Drive limit. Use the browser link printed in the error, then run the script again. |
| Out of memory | `.venv/bin/python experiments/ctm_baselines.py run --kind cond --batch 100` (same for `uncond`), then `... table` |
| `CHECK FAILED` or FID far off | Stop and post the output and the `check_*.png` images |

**Send back:** the whole `results_ctm/` folder.

**Deadline for this step: 19 December, evening.** If CTM does not match by then, we fall back to LoRA on EDM with the
4-jump look-ahead reward, and say so openly in the report.

## Results of steps 1 and 2 (17 December, `step-1-2-results/`)

* **The wrapper is correct.** All 5 FIDs with an authors' value are within 0.03 of it.
* **More calls do not help.** The best FID is at 2 calls (conditional, 1.62) and at 2–4 calls (unconditional, 1.86).
  8 calls are worse, and recall falls for the unconditional model (0.66 to 0.60).
* **The conditional model has nothing left to learn.** Its reward is 0.87; real images get 0.85.
* **RQ1 holds on CTM.** At σ = 80, deterministic 17-jump path, share of images whose estimate already has the final class:

| | CTM jump | CTM denoiser | EDM ODE end point (midterm) | EDM denoiser (midterm) |
|---|---|---|---|---|
| conditional | 89 % | 29 % | 77 % | 31 % |
| unconditional | 72 % | 10 % (chance) | 58 % | 11 % |

* **Noise has a price.** Unconditional model, 4 jumps, jump estimate:

| γ | Agreement at the 3 random jumps | Spread of the dense reward |
|---|---|---|
| 0 | 81 / 82 / 94 % | 0.05 / 0.13 / 0.05 (and no policy to train) |
| **0.5** | **39 / 64 / 93 %** | **0.29 / 0.21 / 0.06** |
| 1 | 17 / 55 / 90 % | 0.35 / 0.24 / 0.08 |

  γ = 0.5 keeps most of the reward signal of γ = 1 and a much more informative first estimate.

**Decision: fine-tune the unconditional model with 4 jumps and γ = 0.5.**

## Step 2 — RQ1 on CTM (done)

**Goal:** test our central claim, that a dense reward needs a clean estimate that is informative early. No training.

```bash
bash experiments/run_ctm_step2.sh
```

About 20 minutes on one 2080 Ti. It can run right after step 1, and can be stopped and restarted. To do both in one go:
`bash experiments/run_ctm_step1.sh && bash experiments/run_ctm_step2.sh`.

At every state of 2,000 sampling paths per model it scores two clean estimates from the same CTM, and compares them with
the final image: the **jump** G(x_t, t, σ_min), and the blurry **denoiser** g(x_t, t, t), the kind of estimate EDM gives.

**Read the result** in `results_ctm/reliability.md` and `results_ctm/fig_reliability_ctm.png`:

| Look at | What it tells us |
|---|---|
| Agreement at σ = 80, jump vs denoiser | The central claim. Midterm values on EDM: denoiser 31 %, ODE end point 77 % (conditional); 11 % and 58 % (unconditional). |
| ΔP of the jump estimate in the 4-jump tables | The dense reward that step 3 would use. If its spread is close to 0, the dense reward has nothing to teach. |
| The same for γ = 0, 0.5 and 1 | Which γ to fine-tune with. With γ = 0 a perfect CTM never changes its x̂₀, so ΔP should be near 0. |

There is no pass/fail here: a different result than expected is still a result. Only stop if the script crashes.

**Send back:** the whole `results_ctm/` folder.

## Results of the step 3 pilot (18 December, `step-3-results/`)

Unconditional CTM, γ = 0.5, 40 epochs, 1 seed. Reward = P(any of the 5 classes) on 500 fixed-noise images.

| Run | LR 1e-4 | LR 3e-4 | FID-5k (3e-4) | Recall (3e-4) |
|---|---|---|---|---|
| original CTM | 0.467 | 0.467 | 23.7 | 0.632 |
| terminal | 0.473 | 0.490 | 21.9 | 0.635 |
| terminal_prox | 0.472 | 0.490 | 21.8 | 0.634 |
| **dense** | 0.505 | **0.565** | **16.8** | 0.616 |
| dense_prox | 0.492 | 0.540 | 18.1 | 0.628 |

* **Dense learns about 4 times faster than terminal** (+0.10 against +0.02 at LR 3e-4), and is still clearly ahead when both
  are given the same number of network calls. The held-out ViT agrees, so this is not reward hacking. One seed only.
* **Nothing has converged after 40 epochs**, so the main run uses 150.
* **LR 3e-4 is better and stable.** It stops early in most epochs (`stopped` 24–35 of 40), which is the KL limit doing
  its job; no overflows, `kl_start` ≤ 0.005.
* **Proximity term (0.01):** costs some reward, keeps recall up for dense (0.628 against 0.616). No class collapse:
  every target class stays at 9–13 % of images, and the samples look normal.
* The pilot measured drift (`kl_ref`) only in the `_prox` runs. From now on every run logs it; the pilot's 0.00 for the
  other runs means "not measured".

**Decision: main run with LR 3e-4, 150 epochs, proximity weight 0.01, all 5 configurations, 3 seeds.**

## Step 3 — LoRA fine-tuning (main contribution; main run ready)

**Goal:** does rewarding every jump (dense) train a CTM better or more stably than rewarding only the final image
(terminal), does that depend on how reliable the intermediate estimate is, and does a proximity term prevent reward hacking?

**Pilot, then the full design:**

```bash
LR=1e-4 bash experiments/run_ctm_step3.sh pilot        # done
LR=3e-4 bash experiments/run_ctm_step3.sh pilot        # done
bash experiments/run_ctm_step3.sh main                 # 5 configurations x 3 seeds; LR 3e-4 is now the default
```

| Configuration | Reward | Proximity term |
|---|---|---|
| `terminal`, `terminal_prox` | final image only | without, with |
| `dense`, `dense_prox` | every jump, from the jump estimate | without, with |
| `dense_blurry` (main only) | every jump, from the blurry denoiser | without |

`dense_blurry` is the control for RQ1: same reward formula and cost as `dense`, but with the estimate that is at chance level
early on. If RQ1 matters for training, it should learn worse than `dense`.

Measured on 2 × 2080 Ti: each pilot 35 min. Main: ~7 h (estimate from the pilot). The pilot's `train_secs` column gives the real speed. Everything can be
stopped and restarted with the same command. Results go to `results_ctm/lora/<settings>/`: `summary.md`, `curves.png`, and
per run `samples.png`, `train_log.csv` and the adapter `lora.pt`.

**After the pilot, check in `curves.png`, `summary.md` and `train_log.csv`:**

| Look at | Good | Otherwise |
|---|---|---|
| Reward curve | clearly above epoch 0 for at least one run | flat: `LR=3e-4`. Collapsing: `LR=3e-5` |
| `kl_start` | below about 0.01 | half-precision noise disturbs the updates: `EXTRA="--fp32"` |
| `skipped`, `stopped` | mostly 0 | skipped: `EXTRA="--fp32"`. Stopped in most epochs: smaller `LR` |
| `kl_ref`, FID and recall of the `_prox` runs | KL clearly lower than without, FID better | no effect: larger `PROX`. Reward does not move: smaller `PROX` |
| `samples.png` | normal images | strange images with a high reward are reward hacking: keep them for the report |

Use the same settings for all configurations, and choose them before starting `main`.

**What is trained**
* 4 jumps with γ-sampling. The first 3 are random, so they are Gaussian policies with a log-probability. The last jump has no
  noise and cannot be trained by RL. It always uses the original CTM, and so does the clean estimate. LoRA acts on the
  random jumps.
* Dense reward: r_k = Q(x̂₀ after the jump) − Q(x̂₀ before it). The final image is the last x̂₀, so the rewards add up to
  Q(final) − Q(first x̂₀). The estimator is frozen, so dense and terminal have the same optimal policy.
* PPO with GAE. The baseline is the batch mean per jump (and per class); there is no critic.
* Task: the 5 midterm classes. `cond`: Q = P(target class). `uncond` has no label, so Q = P(any of the 5 classes).
* FID-5k, precision and recall are measured against those 5 classes.

**Open points for the report**
* A dense epoch uses 2K − 1 = 7 calls per path in the rollout, a terminal one 4. Show the training calls next to the result.
* In `uncond`, the model could reach a high reward by drawing only one or two classes. `final.json` has the share of each
  class (`share_*`), and recall would drop.

* **If it does not learn by 20 December, evening:** one simpler setup on 21 December (one reward, no proximity
  comparison). If that fails too, report it as a negative result.
* **If it is too slow:** go to 2 seeds (`SEEDS="0 1"`) before dropping any of the configurations.

## Step 3b — Extra baselines (second server, one L40S; code ready)

Run by a friend with `RUN_BASELINES_EXTRA.md`: `bash experiments/run_baselines_extra.sh all`, about 4–4.5 h on an L40S (estimate).
Results go to `results_ctm/baselines_extra/`, separate from the main run.

| Part | Baseline | Why |
|---|---|---|
| 1 | Best-of-N (1 and 4 jumps) and the conditional CTM as a ceiling | What you get **without** training, at a known sampling cost |
| 2 | CoCA (arXiv 2505.19196), its advantage formula ported from the authors' code, 3 seeds | A recent step-level credit method: it splits the **final** reward by how much each step moved x̂₀ towards the final image, and never scores x̂₀ with the reward |
| 3 | Reward-gradient fine-tuning (ReFL/DRaFT), 2 learning rates × 3 seeds | The non-RL alternative; FewStepRL (arXiv 2611.08240) found it strongest for few-step models |

CoCA keeps our PPO settings (clip range, learning rate, epochs) so that only the advantages differ; the authors tuned
theirs for 50-step Stable Diffusion. Its x̂₀ is CTM's jump estimate, as for dense.

Our existing runs already stand for published methods: `terminal` = DDPO / RLCM, `terminal_prox` = DPOK.

**Positioning (from the literature check on 18 December):** dense rewards from the predicted clean image in few-step
models already exist (SDPO, arXiv 2411.11727). Our contribution is the controlled answer to *when* they help: the
reliability of the intermediate estimate (step 2 + `dense_blurry`), with a reward design that keeps the optimal policy
of the terminal reward. Name SDPO, CoCA and TempFlow-GRPO in the related work.

## Step 4 — Small controller check on CTM

Score a set of fixed schedules first. Train the PPO controller only if they differ clearly. Set `RLCTM_LEVELS=17`, so the
controller only uses noise levels CTM was trained on.

## Step 5 — Final evaluation

FID-50k, precision **and recall**, held-out ViT accuracy, and runtime including reward time, for the CTM baselines and
every fine-tuned model.

## Step 6 — Fix the 8-call EDM baseline

The midterm's "clear win" (+1.3 and +1.5 points on 37 levels) compares with only two untuned 8-call schedules, because
the random search stopped at 6 calls. Search 7–9 calls as well, then repeat the paired test. Until then, do not call it a win.

## Step 7 — Report

From the course guideline (`docs/CS485_585_Project_Guideline.pdf`):
- [ ] IEEE double-column template
- [ ] At most 8 pages of content; references may go beyond
- [ ] Abstract
- [ ] Literature review
- [ ] Code in PyTorch
- [ ] A clear statement of the novel contribution

Can be written now: introduction, related work, method, and the EDM results (`docs/04_edm_stage.md` and the deck).
Always show recall next to precision; the midterm deck left it out.

---

## What changed in the plan, and why

1. **LoRA fine-tuning now comes before the controller.** The guideline asks for a novel contribution (a new loss,
   functionality or improvement), and says a project should not only tune hyperparameters or move an algorithm to a
   different dataset. Running our midterm controller on another generator is close to that. Fine-tuning a CTM with a
   dense process reward is the new part, and it is what our title promises.
2. **The controller on CTM is now a small check.** In the authors' logs for the two released models, going from 1 to 18 calls never improves FID by
   more than about 0.1, and 18 calls are worse than 1. There is little room for a better schedule.
3. **An x̂₀ is not free on CTM.** EDM gets x̂₀ and the jump from one call. CTM needs one call for each, so a rollout
   that scores x̂₀ at every state costs 2K − 1 calls for K jumps instead of K. We report real calls.
   `CTMSampler.calls` counts them. The midterm's statement that moving to CTM "changes one class" was too optimistic.
4. **The fine-tuning needs γ > 0 for a second reason.** With γ = 0 a perfect CTM stays on one path and its x̂₀ never
   changes, so every dense reward is zero. Step 2 measures how much signal each γ leaves.
5. **CTM ends at σ = 0.002, not 0**, and was trained on 18 fixed noise levels. The wrapper follows both.
6. **Only the random jumps are fine-tuned.** The last jump and the clean estimate stay the original CTM (see step 3).
7. **The unconditional task is "draw any of the 5 classes"**, not "draw this class", because that model takes no label.
8. **A fifth configuration, `dense_blurry`**, was added after step 2. It links RQ1 (is the estimate reliable?) to training.
9. **After the pilot:** LR 3e-4 by default; every run logs its drift from the original CTM; `curves.png` shows reward
   against network calls, so dense and terminal can be compared at the same cost.

## Files added so far

| File | Purpose |
|---|---|
| `experiments/ctm_backend.py` | The CTM wrapper, same interface as `edm_backend.py` |
| `experiments/ctm_baselines.py` | `check`, `run` and `table` |
| `experiments/download_ctm.py` | Checkpoint download with checksums |
| `experiments/run_ctm_step1.sh` | Runs all of step 1 |
| `experiments/ctm_reliability.py` | Step 2: `run` and `report` |
| `experiments/run_ctm_step2.sh` | Runs all of step 2 |
| `experiments/ctm_lora.py` | Step 3: LoRA adapters that can be switched on and off |
| `experiments/train_lora.py` | Step 3: `train` and `table` |
| `experiments/run_ctm_step3.sh` | Step 3: `pilot` and `main` |
| `experiments/train_refl.py` | Step 3b: reward-gradient baseline (same outputs as `train_lora.py`) |
| `experiments/reference_baselines.py` | Step 3b: best-of-N and the conditional ceiling |
| `experiments/run_baselines_extra.sh` | Step 3b: runs all extra baselines |
| `third_party/ctm/` | The authors' network code and licence |
