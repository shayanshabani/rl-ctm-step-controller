# 05 — Final plan and runbook

**Deadline: report due 25 December 2026. Experiments freeze on 23 December.**

This file says what each of us runs, in order. Update the status table when something finishes.

| # | Step | GPU time (2 × 2080 Ti, estimate) | Target date | Status |
|---|---|---|---|---|
| 1 | CTM baselines at 1, 2, 4, 8 calls | ~40 min | 18 Dec | **code ready, needs to be run** |
| 2 | RQ1 on CTM: is its x̂₀ informative early? | ~0.5 h | 18 Dec | code not written yet |
| 3 | LoRA fine-tuning of the CTM: dense vs terminal reward, with and without a proximity term, 3 seeds | ~8 h tuning + ~15 h final | 19–22 Dec | code not written yet |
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

## Step 1 — CTM baselines (ready)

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

## Step 2 — RQ1 on CTM (next)

Repeat the midterm reliability study with x̂₀ = G(x_t, t, σ_min), and put the curve next to EDM's denoiser (31 % at
σ = 80) and ODE end point (77 %). No training. This tests our central claim: dense rewards need an informative early x̂₀.

## Step 3 — LoRA fine-tuning (main contribution)

* Fixed 4-jump schedule with γ > 0, so every jump is a Gaussian policy with a log-probability.
* 2 × 2 design: {terminal, dense} reward × {no proximity term, proximity term}, 3 seeds. 12 final runs after tuning.
* Training must save checkpoints regularly and be able to resume.
* **If it does not learn by 20 December, evening:** one simpler setup on 21 December (one reward, no proximity
  comparison). If that fails too, report it as a negative result.
* **If it is too slow:** go to 2 seeds before dropping any of the four configurations.

**Open question, decided by step 1:** which model to fine-tune. Early signs are that the conditional CTM already gets
almost all of the reward in one call, which leaves little to learn. Compare its P(target) with the `real` row in
`baselines.md`. If the gap is small, we fine-tune the unconditional model, which is also what the proposal starts with.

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
4. **CTM ends at σ = 0.002, not 0**, and was trained on 18 fixed noise levels. The wrapper follows both.

## Files added in step 1

| File | Purpose |
|---|---|
| `experiments/ctm_backend.py` | The CTM wrapper, same interface as `edm_backend.py` |
| `experiments/ctm_baselines.py` | `check`, `run` and `table` |
| `experiments/download_ctm.py` | Checkpoint download with checksums |
| `experiments/run_ctm_step1.sh` | Runs all of step 1 |
| `third_party/ctm/` | The authors' network code and licence |
