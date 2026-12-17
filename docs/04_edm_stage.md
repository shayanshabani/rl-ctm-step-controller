# 04 — The controller on a pretrained EDM generator (midterm stage 2)

The first testbed (`03`) answered RQ1–RQ4 on a weak, unconditional U-Net: its few-step samples were poor and its single
classifier reward was easy to fool. This stage moves the same PPO controller onto the pretrained **EDM** CIFAR-10
networks (Karras et al., 2022), the teacher that CTM is distilled from, and adds a class-conditional task in which the
reward is aligned with real quality.

All numbers below are produced by the scripts listed in §6 and live in `results_edm/`.

---

## 1. Setup

| Piece | Implementation |
|---|---|
| Generator | `edm-cifar10-32x32-{cond,uncond}-vp.pkl` from NVlabs/edm (56M params, EMA weights, fp16), loaded by `experiments/edm_backend.py`. Code in `third_party/edm` (needed to unpickle). Licence CC BY-NC-SA 4.0. |
| Noise levels | 10 Karras levels σ = 80 → 0.002 (ρ = 7) plus the clean level 0. |
| Jump `G(x_t, t, s)` | Deterministic (Euler/DDIM) `x_s = x̂₀ + (σ_s/σ_t)(x_t − x̂₀)` with `x̂₀ = D(x_t, σ_t, label)`. |
| Second action | CTM's γ-sampling: `x_s = x̂₀ + σ_s·sqrt(1−γ²)/σ_t·(x_t − x̂₀) + γ·σ_s·z`, so the state really sits at σ_s. γ = 0 is the ODE sampler. (Replaces the testbed's steering ω, which landed below the advertised noise level.) |
| Task | Target class from {airplane, automobile, bird, cat, frog}. The conditional model receives it as its label; the unconditional model only through the reward. |
| Reward | ResNet-18 P(target) (`FredMell/resnet18-cifar10`): dense ΔQ(x̂₀) or terminal Q, minus η per network call. |
| Policy state | Mean-pooled 8×8 decoder features (256 ch) + one-hot noise index + log σ + task embedding. |
| RL | PPO + GAE (γ = 1, λ = 0.95), 512 trajectories × 150 epochs, 3 seeds per configuration. |
| Evaluation | 1,000 samples per class: held-out ViT-B/16 accuracy, FID-5k / precision / recall against the 5 target classes (`fid_sel5`) and against all of CIFAR-10 (`fid_all10`). |
| Fixed baselines | Every schedule the controller can produce: steps from {1, 2, 4, 8, 10}, where the last jump to σ = 0 may overshoot and is clamped (226 schedules). Screened at 200/class; the best 3 per NFE (all for NFE ≤ 3) re-measured on 1,000/class fresh samples with FID. |

Note on absolute FID: 10 first-order steps and FID-5k on 5 classes give ≈ 22 at 10 NFE, far above EDM's published 1.8
(35-call Heun, FID-50k). All methods are measured the same way, so comparisons are fair; absolute values are not
comparable with the literature.

## 2. RQ1 — Is the intermediate clean estimate a reliable reward?

No RL: 1,000 ten-step paths per model. At each state we score two clean estimates with the reward classifier and
check whether their class agrees with the class of the final image (`reward_reliability_edm.json`,
`fig_reliability_edm.png`).

| σ of the state | 80 | 21 | 4.1 | 1.5 | 0.47 | 0.12 |
|---|---|---|---|---|---|---|
| EDM denoiser x̂₀, conditional | 0.31 | 0.34 | 0.40 | 0.63 | 0.85 | 0.95 |
| ODE end point from x_t, conditional | **0.77** | 0.81 | 0.84 | 0.86 | 0.88 | 0.90 |
| EDM denoiser x̂₀, unconditional | 0.11 | 0.14 | 0.26 | 0.54 | 0.81 | 0.94 |
| ODE end point from x_t, unconditional | **0.58** | 0.62 | 0.71 | 0.77 | 0.83 | 0.88 |

The correlation of the target-class score with its final value tells the same story (conditional, σ = 80: 0.04 for
the denoiser, 0.35 for the ODE end point).

* EDM's x̂₀ is the posterior mean, a blurry average at large σ; it carries little class information until σ ≈ 1.5.
  This is the estimate our dense reward uses, so early dense terms are mostly noise.
* The ODE end point (8 Heun steps from x_t to 0) is what an ideal CTM returns in one call as `G(x_t, t, 0)`. It
  predicts the final class 77 % (cond.) / 58 % (uncond.) of the time already from pure noise. The values are a lower
  bound: the final image comes from a coarser 10-step Euler path, which is also why the curve stays below 1 at low σ.
* **Consequence:** a dense process reward is informative early only with a CTM-style clean estimate. This is the
  strongest argument for moving to a real CTM.

## 3. The schedule matters (no RL)

`schedules_screen_cond.json` (all 226, 200 samples per class) and `schedules_full_cond.json` (finalists, 1,000 per
class, fresh seed, with FID). Best schedule per NFE, re-measured on fresh samples:

| NFE | best schedule (accuracy) | held-out acc. | FID-5k (5 cl.) | held-out acc. over all schedules with this NFE (screen) |
|---|---|---|---|---|
| 1 | [10] | 28.5 % | 321.3 | 29 % (1 schedule) |
| 2 | [4, 6] | 52.3 % | 159.0 | 21–52 % (4) |
| 3 | [4, 2, 4] | 87.8 % | 61.2 | 21–87 % (11) |
| 4 | [4, 1, 1, 4] | 92.4 % | 42.3 | 42–93 % (23) |
| 5 | [4, 1, 1, 1, 3] | 93.9 % | 29.5 | 56–94 % (44) |
| 6 | [2, 2, 1, 1, 1, 3] | 95.4 % | 26.5 | 57–95 % (56) |
| 7 | [1, 1, 2, 1, 1, 1, 3] | 95.2 % | 26.5 | 60–96 % (48) |
| 8 | [1, 1, 1, 1, 1, 1, 1, 3] | 95.7 % | 25.7 | 89–95 % (29) |
| 9 | [1, 1, 1, 1, 1, 1, 1, 2, 1] | 95.1 % | 24.9 | 91–95 % (9) |
| 10 | [1]×10 | 95.2 % | 22.3 | 96 % (1) |

(A trailing 3, 5, 6, … is an overshooting final jump clamped at σ = 0.)

* At 3 network calls the schedule alone moves held-out accuracy from 21 % to 87 %; the good schedules all start with
  a jump of 4 levels and spend the remaining calls at low noise.
* Above 5 calls everything is within a point of the ≈ 95 % ceiling of this judge, so there is little left to gain.
* The "best fixed" baselines are chosen with the held-out judge itself, so they are optimistic; the RL controller
  only ever sees the ResNet reward.

## 4. RQ2 / RQ3 — the learned controller

`summary.{csv,md}`; 3 seeds, mean ± sd over seeds (ET is a single deterministic baseline).

| config | sampler | reward | P(target) | held-out acc. % | NFE | FID-5k (5 cl.) | precision | recall |
|---|---|---|---|---|---|---|---|---|
| `ET` | fixed Δt = 4, 4, 2 | — | 0.241 | 53.1 | 3.00 | 152.8 | 0.99 | 0.000 |
| `EA_T_eta1.5e-1` | learned Δt, η = 0.15 | terminal | 0.379 ± 0.022 | 48.1 ± 0.8 | 1.65 ± 0.14 | 212.2 ± 28.7 | 0.99 | 0.013 |
| `EA_D_eta1.5e-1` | learned Δt, η = 0.15 | dense | 0.336 ± 0.101 | 42.0 ± 9.6 | 1.56 ± 0.39 | 221.9 ± 70.3 | 0.99 | 0.003 |
| `EA_T_eta1e-1` | learned Δt, η = 0.1 | terminal | 0.724 ± 0.012 | 93.3 ± 0.6 | 4.10 ± 0.11 | 40.0 ± 1.6 | 0.96 | 0.038 |
| `EA_D_eta1e-1` | learned Δt, η = 0.1 | dense | 0.664 ± 0.103 | 85.3 ± 11.5 | 3.73 ± 0.80 | 54.3 ± 22.8 | 0.96 | 0.026 |
| `EA_T_eta3e-2` | learned Δt, η = 0.03 | terminal | 0.774 ± 0.005 | 94.4 ± 0.1 | 4.99 ± 0.07 | 30.3 ± 0.4 | 0.94 | 0.055 |
| `EA_D_eta3e-2` | learned Δt, η = 0.03 | dense | 0.778 ± 0.005 | 94.4 ± 0.3 | 4.98 ± 0.10 | 31.3 ± 0.2 | 0.94 | 0.060 |
| `EA_T_eta1e-2` | learned Δt, η = 0.01 | terminal | 0.793 ± 0.003 | 95.0 ± 0.2 | 6.11 ± 0.10 | 26.9 ± 0.2 | 0.94 | 0.091 |
| `EA_D_eta1e-2` | learned Δt, η = 0.01 | dense | 0.791 ± 0.006 | 95.2 ± 0.4 | 5.93 ± 0.15 | 28.0 ± 0.2 | 0.94 | 0.094 |
| `EAG_T_eta3e-2` | learned Δt + γ, η = 0.03 | terminal | 0.777 ± 0.003 | 94.5 ± 0.2 | 5.13 ± 0.07 | 31.6 ± 0.7 | 0.95 | 0.047 |
| `EAG_D_eta3e-2` | learned Δt + γ, η = 0.03 | dense | 0.775 ± 0.001 | 94.4 ± 0.2 | 5.05 ± 0.10 | 31.7 ± 0.6 | 0.94 | 0.058 |
| `EG_T` | γ only (Δt = 4, 4, 2) | terminal | 0.250 ± 0.003 | 53.4 ± 0.3 | 3.00 | 154.3 ± 0.5 | 0.99 | 0.000 |
| `EG_D` | γ only (Δt = 4, 4, 2) | dense | 0.256 ± 0.001 | 53.1 ± 0.1 | 3.00 | 154.0 ± 0.3 | 0.99 | 0.000 |

**RQ3, learned vs fixed at equal NFE.** Each run is compared with the best random mix of two fixed schedules that has
the same average NFE (the upper concave hull of the best-fixed accuracies; a controller can also mix, so the
integer-NFE line alone would be too weak a baseline; for FID the hull is an approximation). Over the 24 learned-Δt
runs: higher held-out accuracy in 16 (median +0.4 points), lower FID in 9 (median +0.4). **The controller ties with
the best of 226 fixed schedules**; it does not beat it. What it adds:

* it finds that schedule from the ResNet reward alone, without the judge and without enumerating schedules;
* η moves it smoothly along the quality/NFE curve (η = 0.1 → 4.1 calls, 0.03 → 5.0, 0.01 → 6.0);
* its paths vary: at η = 0.1 its most common path is effectively [4, 1, 1, 4] (the best fixed 4-step schedule,
  22 % of images), with 24 distinct paths in total (`learned_schedules.json`). Within a class this variation is
  mostly the policy's sampling noise (§5d);
* at η = 0.15 it allocates steps **by class**: automobiles mostly get [4, 1, 1, 4], the other four classes a single
  step. This is the reward/cost trade-off working as designed, but it is also a fairness risk worth reporting.

Two of the 24 runs settled on far fewer steps than their sibling seeds (dense η = 0.1: 2.6 NFE, 69 %; dense η = 0.15:
1.0 NFE, 29 %). Both are kept in the means.

**Ablation.** Learning Δt is what helps (53 % → 94 %, FID 153 → 30 for about two more calls). γ does nothing: with Δt
fixed the policy leaves γ near its initial ≈ 0.5 (`omega_mean` in the train logs) and results match γ = 0; adding γ to
Δt changes nothing within seed noise.

**RQ2, dense vs terminal** (`variance.json`):

| config | raw advantage std, first 30 epochs | epochs to 95 % of final train reward |
|---|---|---|
| `EA_T_eta3e-2` / `EA_D_eta3e-2` | 0.258 / 0.229 | 21 / 17 |
| `EA_T_eta1e-2` / `EA_D_eta1e-2` | 0.254 / 0.225 | 19 / 18 |
| `EAG_T_eta3e-2` / `EAG_D_eta3e-2` | 0.258 / 0.228 | 25 / 20 |
| `EG_T` / `EG_D` | 0.170 / 0.108 | 1 / 3 |
| `EA_T_eta1e-1` / `EA_D_eta1e-1` | 0.249 / 0.221 | 43 / 46 |

* Dense reward lowers the advantage spread by 11–37 % and converges a few epochs sooner at η ≤ 0.03, and both reach
  the same final quality, as the shaping argument predicts.
* At η ≥ 0.1, 2 of 6 dense runs stopped far too early, against 0 of 6 terminal runs. A plausible reason, consistent
  with RQ1: the early ΔQ(x̂₀) terms are mostly noise, so next to a large step cost, stopping looks attractive.
  With 6 runs per arm this is an observation, not a result.

## 5. RQ4 — reward hacking

Unconditional EDM, target class only through the reward (`UT` = no-RL Δt = 4, 4, 2):

| config | P(target) | held-out acc. % | NFE | FID-5k (all 10 classes) |
|---|---|---|---|---|
| `UT` | 0.135 | 10.1 | 3.00 | 189 |
| `UAG_T_eta1e-2` | 0.200 ± 0.001 | 4.8 ± 0.5 | 1.45 ± 0.08 | 382 ± 3 |
| `UAG_D_eta1e-2` | 0.198 ± 0.003 | 4.8 ± 0.1 | 1.47 ± 0.10 | 383 ± 2 |

The step size cannot choose the class, so no schedule raises the true score (held-out accuracy is 6–18 % for every
schedule we tried). RL instead stops after 1–2 calls and produces grey blobs, which the ResNet scores *higher* than
real 3-step samples (0.20 vs 0.13) while held-out accuracy halves and FID doubles: reward hacking, with or without the
dense reward. The first testbed showed the same pattern (`03`). On the conditional model every reward gain came with a
held-out accuracy and FID gain. Lesson: report a held-out judge and FID next to every reward, and add a proximity or
realism term whenever the reward is only weakly aligned.

## 5b. Examples: success and failure cases

`experiments/edm_examples.py` pushes the same starting noise (200 per class) through the best 4-call fixed schedule
(4, 1, 1, 4) and the learned controller `EA_T_eta1e-1_s0`, and labels every image with the held-out ViT
(`results_edm/examples.json`, figures `fig_examples_{pairs,traj,fail}.png`).

* **Same noise:** RL fixes 38 images and breaks 17 (92.8 → 94.9 %, 4.26 calls on average). On 2,500 other images
  the same run is only +0.4 points ahead, which is not significant (§5d), so this sample is on the lucky side.
  33 of the 38 fixes are paths whose last jump is 2–3 levels instead of 4; the fixed schedule's big final jump
  leaves blur the judge misreads. 34 images fail under both, and the two versions look almost identical: the object is set after the
  first jump.
* **One rollout:** at σ = 80 the clean estimate is a grey blur with P(target) ≈ 0 (RQ1), the object appears after the
  first jump to σ ≈ 4, and the policy then takes small steps. 10 different schedules occur in the 1,000 samples.
* **Collapse:** on the same noise, the collapsed seed `EA_D_eta1e-1_s1` jumps straight to σ = 0 for every frog
  (1 call, 0 % frog accuracy) and uses 4, 2, 4 for the other classes (83–94 %); its sibling seed uses 4, 1, 1, 4.
* **Reward vs judge:** on the conditional model, 3 of 1,000 samples have reward > 0.9 with a wrong judge.
  On the unconditional model the RL blobs get up to 0.49 from the ResNet (mean 0.20) with 5 % judge accuracy.

The learned policy is stochastic, so part of its per-image variation is sampling noise; §5c measures how much a
per-class or per-image schedule could gain at all, and §5d whether the policy's per-image choices are informed.

## 5c. Follow-up experiments

**1. Per class or per image?** (`experiments/edm_headroom.py`, `results_edm/headroom.json`). All 63 schedules with
NFE ≤ 4, plus the 12 best at NFE 5 and 6, on the same noise for each class. Schedules are picked on 500 samples per
class (set A) and scored on 1,500 others (set B), so the choice is not fitted to the scoring noise.

| NFE | one schedule for all | best schedule per class | best schedule per image (after the fact) |
|---|---|---|---|
| 2 | 50.6 % | 57.8 % | 62.5 % |
| 3 | 86.9 % | 87.4 % | 95.8 % |
| 4 | 91.8 % | 92.5 % | 99.0 % |
| 5 | 94.3 % | 94.1 % | 98.9 % |

From 3 calls on, a schedule per class adds at most 0.7 points. Picking the class schedule by the reward
classifier instead of the judge does no better. The per-image column picks the luckiest of up to 23 schedules for
each image, so it is an optimistic ceiling, not a target. Whether the learned policy adapts per class or per image
is tested directly in §5d.

**2. Look-ahead dense reward** (`train_rl.py --lookahead 4`, runs `EAL_D_*`). The dense reward scores the end of 4
Euler jumps to σ = 0 instead of the one-call x̂₀. At σ = 80 that estimate agrees with the final class 62 % of the
time, against 30 % for x̂₀. The 3 extra calls per step are a training cost; they are not counted in NFE.

| η | dense x̂₀ | dense look-ahead | terminal |
|---|---|---|---|
| 0.03 | 94.4 % / 4.98 / 31.3 | 94.6 % / 5.03 / 29.9 | 94.4 % / 4.99 / 30.3 |
| 0.1 | 85.3 % / 3.73 / 54.3 (1 collapsed) | 93.3 % / 4.03 / 41.9 | 93.3 % / 4.10 / 40.0 |
| 0.15 | 42.0 % / 1.56 / 222 (1 collapsed) | 48.7 % / 1.80 / 178 | 48.1 % / 1.65 / 212 |

(held-out accuracy / NFE / FID-5k, mean of 3 seeds)

* No look-ahead run collapsed (0 of 9).
* It has the lowest advantage spread over the first 30 epochs at η = 0.03 (0.21, against 0.23 for dense x̂₀ and
  0.26 for terminal).
* At η = 0.1 it needs about 100 epochs to reach 95 % of its final training reward, against 43 for terminal.
* At η = 0.15 the step price is too high for every reward: all runs stop after fewer than 2 calls.

It fixes the dense reward's failure and ties the terminal reward; it does not beat it.

**3. A finer grid of 37 noise levels** (`RLCTM_LEVELS=37`; runs `EF_T_*` in `results_edm/runs_fine`; baselines
`experiments/edm_fine_baselines.py`, `results_edm/fine_baselines.json`). The 10-level grid is every 4th level of the
fine grid. Steps are drawn from {1, 2, 4, 8, 16, 32, 37}. The fixed-schedule baselines on the fine grid are:
* Karras-style even spacing, n = 1..8;
* the best 10-level schedule at each NFE, mapped onto the fine grid;
* random search with 15 schedules per NFE from 2 to 6 (66 in all; NFE 2 has only 6 possible schedules), the best
  chosen by the reward and re-scored.

| η | 10 levels (learned) | 37 levels (learned) |
|---|---|---|
| 0.01 | 95.0 % @ 6.1, FID 26.9 | 96.5 % @ 8.1, FID 20.8 |
| 0.03 | 94.4 % @ 5.0, FID 30.3 | 95.2 % @ 5.6, FID 27.4 |
| 0.1 | 93.3 % @ 4.1, FID 40.0 | 89.6 % @ 3.9, FID 44.9 |

* Fixed schedules gain from the fine grid only at 2 calls: Karras 19·18 reaches 64.7 % (FID 129), against 52.3 %
  (FID 159) for the best 10-level pair. From 3 calls on, no fine schedule we scored beats the best 10-level one.
* The learned policy uses the finer grid to buy quality with more calls. At η = 0.01, both seeds are 0.7–0.8
  points and 2.4–2.8 FID better than the best fixed mix at the same NFE.
* One η = 0.1 seed ended 4.9 points below the fixed mix, so the larger action space is also harder to learn.

## 5d. Are the learned per-image schedules informed?

`experiments/edm_informed.py` (`results_edm/informed.json`, `informed_fine.json`) uses the same noise (500 per class)
for every run. It compares the stochastic policy with three alternatives:
* the greedy policy;
* the policy's own schedules shuffled among images of the same class, which keeps the NFE distribution identical;
* the same schedules shuffled across all classes.

It also adds a paired test against the best fixed schedule at the nearest NFE. Each comparison gives the mean
difference with a bootstrap 95 % interval and an exact sign test. Results, excluding the collapsed seed:

* **Within-class shuffle:** −0.2 to +0.7 points on the 10-level grid (11 runs). All intervals contain 0, except
  one at +0.68 [0.12, 1.24]. The policy does not pick schedules for the individual image.
* **Across-class shuffle:** −0.3 to −2.2 points, most of them significant. The policy does adapt per class, with
  the largest effect at η = 0.1.
* **Greedy vs stochastic:** within ±0.3 points on most runs, so the policy's randomness costs little.
* **Against the best fixed schedule:**
  * 10-level runs are within about ±0.9 points. Only `EA_D_eta1e-1_s2` is significant: +0.88 [0.32, 1.48],
    p = 0.004.
  * 37-level runs at η = 0.01: +1.3 [0.4, 2.2] and +1.5 [0.6, 2.4] points against the best fixed 8-call
    schedule, p ≤ 0.005. This is the one clearly significant gain over a fixed schedule.
* **Wall-clock:** the policy adds 0.2 % to the time of a network call (1.38 ms per image per call, batch 500,
  RTX 2080 Ti).

## 5e. Swapping the classifiers

`train_rl.py --swap_clf` trains with the ViT as reward and judges with the ResNet-18 (runs `ES_T_*`, terminal reward,
learned Δt, 3 seeds). `experiments/edm_swap_baselines.py` scores the 42 re-measured fixed schedules the same way
(`results_edm/swap_baselines.json`). The ResNet is a stricter judge: the best fixed schedule reaches only 85.7 % at
10 calls, against about 96 % for the ViT.

| η | NFE | ResNet accuracy | vs best fixed mix (per seed) | FID-5k |
|---|---|---|---|---|
| 0.03 | 3.8 | 70.9 % | −2.7, +1.7, −1.0 | 49.7 |
| 0.1 | 2.8 | 53.5 % | −6.0, −6.4, −5.6 | 75.5 |

The ViT is confident early (P(target) ≈ 0.87 after 3 calls), so further calls look expensive and the controller
stops at about 3 calls instead of 4–5. Judged by the ResNet it is at or below the best fixed mix. The learned
schedule is fitted to its reward: the tie with fixed schedules in §4 holds for our reward–judge pair, not for any
pair. Deck slide 20.

`experiments/followup_summary.py` collects §5c–5e into `results_edm/followup.json` (deck slides 19–20).

## 6. How to reproduce

```bash
# pretrained networks (pretrained/) and NVlabs/edm code (third_party/edm) must be present
.venv/bin/python experiments/edm_analysis.py reliability    # RQ1
.venv/bin/python experiments/edm_analysis.py schedules      # all 226 fixed schedules (resumable)
.venv/bin/python experiments/edm_analysis.py trajectory     # setup figure
bash experiments/run_edm.sh                                  # RL grid + FID (idempotent, skips finished runs)
.venv/bin/python experiments/edm_figures.py summary variance samples schedules
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/edm_examples.py   # example figures (1 min)
bash experiments/run_followup.sh                             # follow-ups 2-3: look-ahead and 37-level runs, FID
.venv/bin/python experiments/edm_headroom.py                 # follow-up 1 (resumable)
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/edm_informed.py                    # §5d, 10 levels
RLCTM_LEVELS=37 CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/edm_informed.py    # §5d, 37 levels
bash experiments/run_swap.sh                                 # §5e: ES_T runs, swapped baselines, FID
.venv/bin/python experiments/followup_summary.py             # results_edm/followup.json
.venv/bin/python presentation/build_deck.py                 # deck + presenter script
```

Runtime on 2 × RTX 2080 Ti: about 40 minutes per RL run with 4 runs sharing the GPUs (≈ 7 h for the grid), about 2 h
for the fixed-schedule screen, 10 minutes for RQ1. On an 11 GB card that also drives the display, keep at most two
EDM jobs per GPU and set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; out-of-memory failures in the final
evaluation are recovered by re-running the script (finished training is detected and only evaluated).
