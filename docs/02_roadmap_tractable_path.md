# 02 — A tractable path for the course project

Goal: answer the research questions in our proposal with experiments that fit **one or two RTX 2080 Ti (11 GB)** and a semester.

Guiding rule: **every stage produces a result that is presentable on its own**, so the project degrades gracefully if a later stage slips.

---

## Stage 1 — First implementation: toy testbed (done for the midterm, `experiments/`)

A small ε-prediction U-Net and a classifier oracle, so a full RL run takes about 20 minutes:

1. Base generator trained on 10 Karras noise levels (`train_base.py`), sampled from σ = 45.3 down to 0.
2. Clean 2×3 ablation with **independent switches**:
   * action ∈ {steer-only (Δt = 4 fixed), adaptive-Δt only, adaptive-Δt + steer};
   * reward ∈ {terminal, dense}, with the same step cost η for all.
3. No-RL teacher baselines at 1/2/3/5/10 NFE.
4. Held-out evaluation classifier (ViT-B/16), never used as a reward.
5. FID / precision / recall (torch-fidelity) and wall-clock time.
6. PPO masked to valid steps; γ = 1, so dense and terminal have the same optimum (shaping argument).
7. Step-cost sweep η ∈ {0.01, 0.003, 0.001, 0} for the Δt-only configs, compared at matched NFE with every fixed 2- and 3-step schedule. 3 seeds for every configuration.

Purpose: a cheap lab to debug the RL machinery and get first answers to RQ1–RQ4 before touching the expensive CTM. Results are in `03_code_assessment.md`.

## Stage 1b — Pretrained EDM teacher (done for the midterm, `experiments/edm_backend.py`)

The same controller on the pretrained EDM CIFAR-10 networks (CTM's teacher): class-conditional task with an aligned
reward, γ-sampling as the second action, all 226 reachable fixed schedules as baselines, RQ1 with an ODE-endpoint
estimate as a stand-in for a CTM's x̂₀. Results in `04_edm_stage.md`. Moving to CTM now only means replacing
`EDMSampler.features` / `step` with CTM's `G(x_t, t, s)`.

## Stage 2 — Swap in the real CTM (first half after midterm)

* Official CIFAR-10 CTM code: `github.com/Kim-Dongjun/ctm-cifar10` (linked from `sony/ctm`). Checkpoints are in a Google Drive folder from the README. It is unconditional, EDM teacher, SongUNet (DDPM++), FID ≈ 1.7 at 1 NFE.
* Write a thin wrapper `G(x_t, t, s)` and `x̂0(x_t, t) = G(x_t, t, σ_min)`. The rest of our code only needs these two calls.
* Reproduce the baselines from the proposal: **CTM at 1, 2, 4, 8 NFE** (FID-10k/50k, runtime).
* **RQ1 study, no RL needed:** for many trajectories, log Q(x̂_0) at every t and correlate it with final Q and with final per-sample realism. Plot reliability vs σ. This is cheap, novel for our write-up, and directly answers "is intermediate feedback trustworthy?".

Choice of Q for **unconditional** CIFAR-10 (decide as a team):
* (a) classifier confidence `max_c p(c|x)` or negative entropy (Inception-Score-like per-sample),
* (b) a realism score: CTM's own discriminator (CTM training uses a GAN loss, so the checkpoint dir may contain D), or a Inception-feature k-NN distance to real data,
* (c) keep the class-target task (class-conditional CTM checkpoint also exists in that repo).
Recommendation: (c) for continuity with Stage 1, plus (a) as a second reward to test generality.

## Stage 3 — RL on the CTM (main contribution)

Two separate, smaller problems instead of one big one:

**3a. Schedule controller (frozen CTM).** Policy picks the next time `t_{k+1}` from a small grid, or "stop now and jump to 0". Same PPO code as Stage 1. Compare dense vs terminal reward at equal η, and learned vs fixed 2/4/8-step schedules, at **equal average NFE and equal wall-clock**.

**3b. Fine-tune the CTM weights** (the "RL fine-tuning" in our title). Keep it cheap:
* LoRA / last-blocks-only fine-tuning of the SongUNet, fixed short schedule (e.g. 2 or 4 steps).
* Make the policy stochastic with Gaussian noise injection at each jump (CTM's γ-sampling), so log-probs exist (DDPO-style). Alternatively, use reward-weighted regression / DPO-style objectives, which are more stable on small GPUs.
* Reward: terminal vs dense (per-jump ΔQ of x̂_0).
* Regulariser: proximity to the frozen CTM (KL on the Gaussian step or L2 on outputs). Track FID and recall to catch reward hacking.

## Stage 4 — Evaluation and write-up

* Quality vs NFE **and** quality vs runtime (incl. reward-model time).
* FID, precision/recall, reward on held-out classifier, diversity (recall, LPIPS between samples).
* Training stability: return curves over **3 seeds**, advantage variance (dense vs terminal).
* ImageNet-64 only if Stages 2–3 finish early (the class-conditional ImageNet-64 CTM is large; on a 2080 Ti it is inference-only feasible).

---

## Timeline (suggested)

| Weeks | Work | Output |
|---|---|---|
| Done | Stage 1 | Midterm presentation |
| +1 | CTM checkpoint running, baselines 1/2/4/8 NFE + FID | Table: CTM baselines |
| +2 | RQ1 reward-reliability study | Correlation plot vs σ |
| +3–4 | 3a schedule controller on CTM, dense vs terminal, 3 seeds | Pareto plot |
| +5–6 | 3b LoRA fine-tune, with/without proximity term | FID/recall vs reward |
| +7 | Ablations, write-up | Final report |

## Team split (4 people)

1. CTM integration + baselines + FID pipeline.
2. RQ1 reliability study + reward models (Q options).
3. PPO schedule controller (port Stage 1 code to CTM).
4. RL fine-tuning (LoRA, KL), reward-hacking checks.

## What NOT to promise

* Beating the teacher on FID with a frozen-model sampler. A reward-tuned model usually trades FID for reward.
* Stable Diffusion / CLIP experiments. They are out of scope for our compute and not in our proposal.
* Any classifier-score improvement without FID and a held-out judge next to it.
