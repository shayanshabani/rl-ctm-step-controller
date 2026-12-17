# 01 — Project understanding

CS585 Deep Generative Networks, Bilkent, 2026 — Team 1
(Aylin Nekahdari, Mohammad Jalal Nematbakhsh, Maryam Pirzadeh, Mohammadshayan Shabani)

This file covers three things:
* what the project is about;
* the formulation and research questions from our proposal;
* what our first implementation contains;
* the second stage, the same controller on a pretrained EDM generator (details and results in `04_edm_stage.md`).

---

## 1. Materials

| File / folder | What it is |
|---|---|
| `CS585_Project_Proposal_team1.pdf` | Our proposal (2 pages): "RL-CTM: Reinforcement Fine-Tuning of Consistency Trajectory Models via Dense Process Rewards". |
| `experiments/` | Our first implementation: the CIFAR-10 testbed, PPO controller, evaluation and analysis scripts. |
| `results/` | Logs, metrics and figures from the midterm experiments. |
| `presentation/` | Midterm deck (`RL-CTM_midterm.pdf` / `.pptx`) and presenter script. |
| `docs/02_roadmap_tractable_path.md` | Plan to the final. |
| `docs/03_code_assessment.md` | What we ran, results, and whether the implementation is enough. |

---

## 2. Background in five lines

* **Diffusion / score models** generate by integrating the probability-flow ODE from noise (large σ) to data (σ ≈ 0). Good quality needs many network calls (NFEs).
* **Consistency models (CM)** learn a one-shot map `x_t → x_0`. They are fast, but adding more steps does not help much.
* **Consistency Trajectory Models (CTM, Kim et al., ICLR'24)** learn `G_θ(x_t, t, s)`, a jump from any time t to any earlier time s. So one network gives 1-step sampling, multi-step sampling, and an "anytime" clean estimate `x̂_0 = G_θ(x_t, t, 0)`.
* **RL for diffusion (DDPO, DPOK, RL for CMs)** optimises non-differentiable rewards, usually with a reward **only at the end** (sparse, outcome supervision). This makes credit assignment hard.
* **Dense / process rewards (PRM, CoCA, VARD, DenseGRPO)** give feedback at intermediate steps.

---

## 3. The core idea

Treat sampling as an MDP:

* **State:** `s_k = (x_{t_k}, t_k)` plus network features.
* **Action:** how far to jump next (`Δt`, i.e. the next time `t_{k+1}`), and optionally a stochasticity or "steering" knob.
* **Transition:** one generator call, `x_{t_{k+1}} = G_θ(x_{t_k}, t_k, t_{k+1})`.
* **Dense process reward** (proposal, Eq. 1):

  `r_k = Q(x̂_{0|t_{k+1}}) − Q(x̂_{0|t_k}) − η · Cost(t_k, t_{k+1})`

  Q scores the *predicted clean image* at each step, so every jump gets immediate credit or blame. The cost term pushes towards fewer or cheaper steps, i.e. an adaptive schedule.

**Key property worth saying in the presentation:** summed over a trajectory, the Q-differences telescope to `Q(final) − Q(start)`.
* `Q(start)` does not depend on the actions, so **the dense reward is potential-based reward shaping** (Ng, Harada & Russell, 1999).
* It therefore has the same optimal policy as the final-only reward (with γ = 1). It only changes the *variance and credit assignment* of learning.
* So the question "does intermediate feedback help?" is exactly whether that variance reduction is real when x̂_0 is noisy early on.

---

## 4. Scope of the proposal

| Aspect | Our proposal |
|---|---|
| Generator | **Pre-trained CTM** (official CIFAR-10 checkpoint), possibly ImageNet-64 later |
| What RL changes | (a) **fine-tune the CTM** with RL, and (b) choose sampling times |
| Main question | **Do intermediate x̂_0 rewards actually predict final quality, and do they help vs final-only rewards?** |
| Reward | Q(x̂_0) quality score, with cost η measured in **runtime**, not just NFE |
| Baselines | CTM at 2, 4, 8 NFE; terminal-reward fine-tuning; intermediate-reward; adaptive schedule |
| Metrics | **FID, precision/recall**, reward alignment, diversity, training stability, quality vs NFE **and** vs wall-clock |
| Risks named | Unreliable early rewards, reward hacking, drift from the pre-trained CTM (KL / proximity constraint) |

Research questions:

* **RQ1 (reward reliability):** Does ΔQ(x̂_0) at step k correlate with the final quality change? At what noise level does x̂_0 become trustworthy?
* **RQ2 (dense vs terminal):** At the same budget, does the dense reward give faster, more stable learning or better final quality than a final-only reward?
* **RQ3 (adaptive schedule):** At the same *average* NFE or runtime, does a learned schedule beat fixed CTM schedules (2/4/8 NFE)?
* **RQ4 (safety):** Does optimisation hack the reward (high Q, worse FID / recall)? Does a proximity constraint fix it?

---

## 5. Our first implementation (`experiments/`)

A small testbed that we can train end to end in minutes. It lets us debug the RL controller, the reward and the evaluation before moving to a real CTM.

| Piece | Implementation |
|---|---|
| Generator | Unconditional ε-prediction U-Net (`UNet32`, 128 ch, 3.55M params) trained 25k steps on CIFAR-10 at 10 Karras noise levels (`train_base.py`). Not a CTM. DDIM-style jumps between noise levels play the role of `G(x_t, t, s)`. |
| Transition | `x_s = x̂_0 + σ_s ε̂`, plus optional steering `+ ω (x̂_0 − x_t)` with ω ∈ [0, 1]. |
| Policy / value | 2-layer MLPs on [mean-pooled U-Net bottleneck, σ-embedding, task embedding]. Δt ∈ {1, 2, 4, 8, 10} (categorical), ω logit-normal. |
| Reward oracle Q | ResNet-18 CIFAR-10 classifier (`FredMell/resnet18-cifar10`): probability of a target class drawn from {airplane, automobile, bird, cat, frog}. |
| Reward | Dense ΔQ(x̂_0) or terminal Q(x_0), with the same step cost η per NFE for both. |
| RL | PPO + GAE (γ = 1, λ = 0.95), 4 epochs × 512-sample minibatches, 512 trajectories per epoch, 300 epochs. Steps taken after a trajectory finishes are masked. |
| Ablation | Independent switches: action ∈ {steer only (Δt = 4 fixed), adaptive Δt, both} × reward ∈ {terminal, dense}; plus a no-RL teacher (Δt = 4, 4, 2). 3 seeds each. |
| Held-out judge | ViT-B/16 fine-tuned on CIFAR-10 (99.2 % test accuracy), never used as a reward. |
| Metrics | FID-5k (torch-fidelity) vs CIFAR-10 train; precision / recall vs a 10k subset; NFE; held-out accuracy. |

One design point worth knowing: because `x̂_0 − x_t = −σ_t ε̂`, the steered update equals `x_s = x̂_0 + (σ_s − ω σ_t) ε̂`. In other words, steering is a hidden step-size change: the state lands at a lower noise level than the σ_s the network is told next. The results (see `03`) show steering mostly helps the controller fool the classifier.

## 6. Second stage: the controller on pretrained EDM (`experiments/edm_backend.py`)

The testbed generator was too weak to say much about few-step sampling. The second stage keeps the MDP, the PPO code and
the evaluation, and swaps in the pretrained EDM CIFAR-10 networks (Karras et al., 2022), the teacher that CTM is
distilled from.

| Piece | Change from the testbed |
|---|---|
| Generator | EDM `edm-cifar10-32x32-{cond,uncond}-vp` (56M params), 10 Karras levels σ = 80 → 0.002 plus σ = 0 |
| Jump | Euler/DDIM `x_s = x̂₀ + (σ_s/σ_t)(x_t − x̂₀)` |
| Second action | CTM's γ-sampling (re-noise to the correct level) instead of the steering ω |
| Task | Conditional model: the target class is the label, so the reward is aligned with real quality. Unconditional model kept as the misaligned case. |
| Baselines | Every fixed schedule the controller can produce (226), not only one teacher schedule |

Headline results (numbers in `04`): the learned step size matches or slightly beats the best mix of fixed schedules
at equal NFE; EDM's own x̂₀ is a poor early reward while an ODE end point (what a CTM returns) is a good one; dense and
terminal rewards reach the same optimum; the misaligned unconditional case is hacked.
