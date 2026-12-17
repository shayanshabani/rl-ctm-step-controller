# 03 — First implementation: what we ran, results, and whether it is enough

Hardware: 2 × RTX 2080 Ti (11 GB), 6 CPU cores, 60 GB RAM. Python 3.12 venv in `.venv/` (torch 2.15, timm 1.0.31, torch-fidelity 0.4).

---

## 1. What we ran

| Run | Code | Output |
|---|---|---|
| A. Base generator | `experiments/train_base.py`: ε-prediction U-Net, 25k steps, 10 Karras noise levels (~17 min on one GPU) | `results/base_unet32_eps_25k.pt` |
| B. RQ1 reliability | `experiments/reward_reliability.py`: Q(x̂₀) along 2,000 fixed 10-step paths, plus a sample-path figure | `results/reward_reliability.json`, `results/fig_trajectory.png` |
| C. No-RL sweep | `experiments/eval_fid.py sweep`: fixed schedules at 1/2/3/5/10 NFE, FID-5k + precision/recall | `results/teacher_sweep.json`, `results/teacher_fixed_nfe*.png` |
| D. RL grid | `experiments/train_rl.py` via `run_grid.sh`: teacher + 6 configs × 3 seeds, 300 PPO epochs each, η = 0.01; `run_eta_sweep.sh`: η = 0 for the four adaptive configs and η ∈ {0.001, 0.003} for the Δt-only configs, 3 seeds each | `results/runs/<config>_s<seed>/` |
| E. Metrics | `eval_fid.py runs`, `make_figures.py` | `results/summary.md`, `results/variance.json`, figures |
| F. Fixed-schedule check | `experiments/schedule_analysis.py`: every fixed 2- and 3-step schedule; schedules the η = 0 policies learned | `results/fixed_schedules.json`, `results/learned_schedules.json` |

Reproduce everything:

```bash
.venv/bin/python experiments/train_base.py
bash experiments/run_grid.sh && bash experiments/run_eta_sweep.sh
.venv/bin/python experiments/eval_fid.py runs results/runs
.venv/bin/python experiments/eval_fid.py sweep
(cd experiments && ../.venv/bin/python reward_reliability.py && ../.venv/bin/python schedule_analysis.py)
.venv/bin/python experiments/make_figures.py
.venv/bin/python presentation/build_deck.py           # writes the .pptx and presenter_script.md
# PDFs: convert the .pptx with LibreOffice; presentation/script_to_pdf.py builds presenter_script.pdf
```

---

## 2. Implementation notes

* **Noise levels.** `karras_sigmas(10)` gives `[0, 0.002, 0.017, …, 24.4, 45.3]`, indexed clean → noisy. Sampling starts at index 10 (σ = 45.3, pure noise) and every action moves to a lower index. The base model is trained only on these 10 nonzero levels, which is why its quality is limited.
* **Masking.** Once a trajectory reaches σ = 0, later steps are excluded from the PPO loss and from GAE. Advantages are normalised over valid steps only.
* **Same cost for everyone.** Dense and terminal rewards use the same η per NFE, and γ = 1. So, by the shaping argument, they have the same optimal policy.
* **Independent switches.** `--control_dt`, `--control_omega` and `--reward` are separate flags, so each comparison changes exactly one factor.
* **Two classifiers.** The ResNet-18 is the reward. The ViT-B/16 is only a judge and never enters training.
* **Steering.** Because `x̂₀ − x_t = −σ_t ε̂`, the steered update is `x_s = x̂₀ + (σ_s − ω σ_t) ε̂`. It lands at a lower noise level than the σ_s the network is told next, so it is a hidden step-size change.

---

## 3. Results

All numbers come from `results/summary.md` (raw values in `results/summary.csv`), and the presentation uses the same files.
* **Acc.** is the share of 1,000 samples per target class that the held-out ViT assigns to that class (chance is 10 %).
* **FID** is FID-5k against the 50k CIFAR-10 training images.
* **Precision** is computed against a 10k subset. Recall is ≤ 0.01 for every run, so it is not shown.

### 3.1 No-RL baseline (run C)

| NFE | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| FID | 403 | 401 | 254 | 105 | 95 |
| Precision | 0.01 | 0.01 | 0.54 | 0.94 | 0.92 |

The 3-step schedule (Δt = 4, 4, 2) is the "teacher" that RL starts from.
The 2-NFE entry uses Δt = [8, 2], which is a poor choice: [2, 8] reaches FID 319 (§3.4).

### 3.2 RQ1: reliability of Q(x̂₀) (run B)

Setup: 2,000 fixed 10-step trajectories.
* For σ ≥ 5.8, the class of x̂₀ agrees with the final class only 26 % of the time (the classifier gives one fixed label), and the correlation is ≈ 0.05.
* Agreement reaches 50 % at σ ≈ 1 and ≥ 85 % at σ ≤ 0.085.

So for this ε-model, a dense reward is noise for the first half of the trajectory.

### 3.3 Ablation, η = 0.01, 3 seeds (run D)

| Config | P(target) | Acc. | NFE | FID | Precision |
|---|---|---|---|---|---|
| Teacher (Δt 4,4,2) | 0.148 | 15.4 % | 3.0 | 254 | 0.54 |
| Steer, terminal | 0.178 | 12.4 % | 3.0 | 392 | 0.08 |
| Steer, dense | 0.181 | 12.5 % | 3.0 | 404 | 0.05 |
| Adaptive Δt, terminal | 0.183 | 13.3 % | 1.50 | 334 | 0.21 |
| Adaptive Δt, dense | 0.179 | 10.9 % | 1.25 | 356 | 0.13 |
| Adaptive + steer, terminal | 0.168 | 7.7 % | 1.01 | 438 | 0.01 |
| Adaptive + steer, dense | 0.168 | 8.0 % | 1.00 | 456 | 0.00 |

* **Reward hacking.** Every RL configuration raises the optimised score, and none beats the teacher on the held-out judge or on FID. With a step cost, the controller collapses to one jump from σ = 45, and the resulting noise is scored as highly as real samples.
* **RQ2 (dense vs terminal).** Dense reward lowers the raw advantage std in the first 50 epochs by 12–18 % in all three action spaces (`results/variance.json`), as the shaping argument predicts. Final quality is no better, and epochs-to-convergence are mixed.

### 3.4 η = 0 follow-up (3 seeds)

| Config | P(target) | Acc. | NFE | FID | Precision |
|---|---|---|---|---|---|
| Adaptive Δt, terminal | 0.223 | 22.4 ± 1.6 % | 4.1 ± 1.3 | 170 ± 26 | 0.70 |
| Adaptive Δt, dense | 0.233 | 24.8 ± 0.9 % | 3.5 ± 0.3 | 175 ± 7 | 0.66 |
| Adaptive + steer, terminal | 0.311 | 22.2 ± 1.9 % | 6.4 ± 0.4 | 330 ± 36 | 0.56 |
| Adaptive + steer, dense | 0.337 | 23.8 ± 1.9 % | 6.7 ± 0.5 | 339 ± 38 | 0.58 |

* **The step cost caused the collapse.** Without it, Δt-only policies beat the teacher on the held-out judge (22–25 % vs 15 %) and on FID (170–175 vs 254).
* **But steps are free at η = 0.** The policies use 3.5–4.1 NFE instead of 3, so this is not a matched-NFE comparison (that is §3.5).
* **Steering ω only adds reward through off-manifold images** (FID 330–339 at 6–7 NFE). The η = 0 samples also show per-class hacking: the cat row is noise.
* Learned schedules (seed 0, `results/learned_schedules.json`):
  * The terminal policy mostly plays Δt = 2, 4, then the rest (59 % of samples), and plays [2, rest] for cat.
  * The dense policy is more diverse: 70 distinct schedules, top choice [4, 1, 1, rest].

### 3.5 Step-cost sweep (RQ3 at matched NFE, 3 seeds per point)

Δt-only configurations at η ∈ {0.01, 0.003, 0.001, 0} (mean over 3 seeds):

| η | Terminal: Acc. / NFE / FID | Dense: Acc. / NFE / FID |
|---|---|---|
| 0.01 | 13.3 % / 1.5 / 334 | 10.9 % / 1.25 / 356 |
| 0.003 | 19.4 % / 2.9 / 206 | 22.2 % / 3.0 / 195 |
| 0.001 | 20.2 % / 3.4 / 191 | 22.5 % / 3.7 / 176 |
| 0 | 22.4 % / 4.1 / 170 | 24.8 % / 3.5 / 175 |

Every fixed 2- and 3-step schedule from the same Δt set (run F):

| Schedule | [2,8] | [8,2] | [1,1,8] | [1,8,1] | [2,4,4] | [4,2,4] | [4,4,2] | [8,1,1] |
|---|---|---|---|---|---|---|---|---|
| Acc. | 18.3 % | 5.7 % | 18.5 % | 12.9 % | 9.7 % | 7.5 % | 14.2 % | 5.6 % |
| FID | 319 | 401 | 321 | 361 | 175 | **158** | 254 | 401 |

For a fixed schedule, "Acc." is just how often an unconditional sample lands in the target class.

* **A sharp threshold.** Between η = 0.003 and 0.01 the controller goes from ~3 steps to ~1 step. A likely reason: an extra step adds only ~0.01–0.03 to P(target), so once η is of that size, dropping steps pays.
* **RQ3 at matched NFE.** At η = 0.003 (~3 NFE) the learned schedule reaches 19–22 % held-out accuracy, more than every fixed 3-step schedule (best: [1,1,8], 18.5 % at FID 321).
  * Its FID (195–206) beats every fixed 3-step schedule except [2,4,4] (175) and [4,2,4] (158), and those two hit the target class under 10 % of the time.
  * So the learned schedule is on the accuracy/FID Pareto front at 3 NFE, not a strict win.
* **RQ2 again.** Where the controller does not collapse (η ≤ 0.003), dense is 2–3 points higher on held-out accuracy at every η, with equal or better FID except at η = 0. The effect is consistent but small (about 1–2 seed standard deviations).

---

## 4. Small checks

| Check | Result |
|---|---|
| Reward ResNet-18 accuracy, 1,000 CIFAR-10 test images | 91.6 % |
| Held-out ViT-B/16 accuracy, same images | 99.2 % |
| Reward ResNet-18 on a flat grey image | airplane 0.29, bird 0.24, ship 0.18 |
| Base U-Net parameters | 3.55 M |
| Base U-Net training | 25k steps, ~17 min on one 2080 Ti |

The grey-image row is why a classifier score alone is not evidence: an off-manifold image can score well above chance.

---

## 5. Verdict, midterm scope and advice

### 5.1 Is the first implementation enough for the course project?

**Enough for the midterm, not for the final.** It is a working end-to-end testbed: generator, MDP wrapper, PPO controller, a clean ablation, a held-out judge and FID. It has already answered first versions of RQ1–RQ4, with 3 seeds per configuration. It cannot answer the proposal's questions about CTMs, for two reasons:

1. The generator is a 3.6M-parameter ε-prediction U-Net, not a CTM, and its few-step quality is low (FID 254 at 3 NFE).
2. The reward is a single classifier that is easy to fool, with no realism or proximity term.

For the final we need the official CIFAR-10 CTM checkpoint, or at the least a better-trained EDM-style model.

**Update:** the second midterm stage (`04_edm_stage.md`) already moves the controller onto the pretrained EDM networks,
which fixes the first point and gives an aligned reward through the class-conditional task. The midterm deck is built
on those results; this testbed is kept for RQ1 and RQ4 contrast.

### 5.2 What to report at the midterm

| Include | Slide(s) | Why |
|---|---|---|
| Background story: diffusion → its cost → consistency models → CTM → who picks the steps (RL, process rewards) | 2–7 | Why the question exists; slide 6 shows the schedule matters (no RL) |
| Method: the MDP with its equations, why the dense reward keeps the optimum, RQ1–4, setup | 8–10 | Our contribution and framing |
| RQ1: denoiser x̂₀ vs ODE end point | 11 | The argument for CTM |
| RQ3 learned vs fixed, ablation, RQ2 curves | 12–14 | Main results, honestly framed |
| Examples: same noise fixed vs learned, one rollout step by step, failure modes | 15–17 | What the numbers look like; success and failure cases |
| RQ4: testbed and unconditional EDM vs conditional EDM | 18 | When the reward gets hacked |
| Follow-ups: per-class vs per-image headroom, look-ahead dense reward, 37-level grid | 19 | Where the gain comes from; what helps |
| Robustness: paired tests on the same noise, shuffled schedules, swapped classifiers, cost | 20 | How far the results hold |
| Takeaways + plan to CTM, Questions | 21–23 | What is and is not claimed; what comes next |
| Backup: related work (2 slides), key equations, more samples | 24–27 | Shown only if asked |

Do **not** present any classifier score without FID next to it, or any claim about a real CTM yet.

### 5.3 Advice for the second half

1. **Switch to a real CTM.** Use the official CIFAR-10 checkpoint (github.com/sony/ctm, CIFAR-10 code at github.com/Kim-Dongjun/ctm-cifar10). Wrap `G(x_t, t, s)` and x̂₀ = `G(x_t, t, 0)`, and rerun RQ1 first.
2. **Fix the reward before tuning the RL.** Add a realism or proximity term, for example LPIPS or L2 to the frozen sampler's output at the same seed, or a KL to the base policy. Otherwise every method finds the classifier's blind spot.
   For unconditional CIFAR, prefer Q = Inception score, an aesthetic score, or class-conditional log-probability from a CTM guided by a held-out classifier.
3. **Always report FID (and precision/recall) plus a held-out judge.** Report them per class too, since hacking can hit a single class.
4. **Measure cost in wall-clock**, including the reward model's own forward passes when dense rewards are used.
5. **Keep 3 seeds and matched-NFE comparisons** against the full fixed-schedule set, as in §3.4–3.5, not only against one teacher schedule.
6. **Keep η as a sweep, not a constant.** On the CTM, run the same η grid and report the accuracy/FID-vs-NFE Pareto plot; also try a finer grid between 0.003 and 0.01, where the collapse happens.
7. **Steering:** drop it, or replace it with an interpolation `x̂₀ + (1−α) σ_s ε̂`, which stays on the noise level the network expects.
8. **Housekeeping:** use [2, 8] instead of [8, 2] as the 2-NFE baseline. Keep the grid scripts idempotent, as they are now, so a crash does not lose runs.
