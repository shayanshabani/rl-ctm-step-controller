# 06 — Final report outline (draft 1, 18 December)

Format from the course guideline: IEEE double-column template (Overleaf), **at most 8 pages of content** (references can
go beyond), abstract, literature review, PyTorch code. The proposal used the same template, so start from its `.tex`.

**The draft of every section that can be written now is in `report/` (LaTeX, compiles to 7 pages). This outline stays as the plan.**

Text in `[brackets]` is a placeholder. `[3c]` marks numbers that come from step 3c (`RUN_FRONTIER.md`), still running.
Everything else can be written now.

---

## Title and authors

**RL-CTM: Reinforcement Fine-Tuning of Consistency Trajectory Models via Dense Process Rewards**

Aylin Nekahdari, Mohammad Jalal Nematbakhsh, Maryam Pirzadeh, Mohammadshayan Shabani

(The proposal's title. It still fits: the fine-tuning with dense rewards is the main part.)

## Page budget

| Section | Pages | Figures and tables | Can be written now? |
|---|---|---|---|
| Abstract | – | – | yes, except the 3c sentence |
| I. Introduction | 0.75 | Fig. 1 (overview) | yes |
| II. Related work | 0.75 | – | yes |
| III. Background: CTM | 0.4 | – | yes |
| IV. Method | 1.2 | Algorithm 1 (optional) | yes |
| V. Experimental setup | 0.7 | – | yes |
| VI. Results | 2.7 | Fig. 2, 3, 4, 5; Tables I, II | yes, except VI-D |
| VII. Earlier stage: a step-size controller on EDM | 0.5 | Table III (small) | yes |
| VIII. Discussion and limitations | 0.6 | – | mostly |
| IX. Conclusion | 0.3 | – | after 3c |
| **Total** | **~7.9** | | |

---

## Abstract (draft, ~170 words)

> Few-step generators such as consistency trajectory models (CTMs) can produce an image in one to four network calls,
> but they are trained to copy a diffusion teacher, not to maximise a quality score. Reinforcement learning (RL) can
> fine-tune them for a reward, but a reward given only for the final image does not tell which step helped. We study
> dense, step-level rewards for CTM fine-tuning. The reward of a step is the change in the score of CTM's own
> clean-image estimate, which keeps the best policy of the final-image reward. We first show that this estimate is
> reliable already from pure noise: it predicts the final class for 72% of images at the highest noise level, while
> the usual denoiser estimate is at chance level (10%). We then fine-tune a CTM on CIFAR-10 with LoRA and PPO. The dense
> reward reaches the same reward with about 23% fewer network calls and 40% fewer epochs than the final-image reward.
> With an unreliable estimate the gain disappears. [3c: At equal reward, its image quality is … .] We also compare with
> CoCA, reward-gradient fine-tuning and best-of-N sampling, and show that a held-out classifier does not detect reward
> hacking.

---

## I. Introduction (0.75 page)

Paragraph plan:
1. **Context.** Diffusion models are slow (many network calls). Consistency models and CTMs make an image in 1–4 calls.
   But they are trained to imitate a teacher, so they do not directly optimise what we care about.
2. **RL fine-tuning and its problem.** RL can optimise any reward, even a non-differentiable one (DDPO, RLCM). Usually
   the reward comes only at the end. With few steps, each step makes a large change, so it matters which step gets
   the credit.
3. **Our idea.** Give each step a reward: how much it raised the score of the clean-image estimate. A CTM can jump
   to the clean image from any noise level, so this estimate is meaningful early, unlike the blurry denoiser output
   of a normal diffusion model.
4. **Main question in plain words.** When does a dense reward help? Our answer: when the intermediate estimate is
   reliable.
5. **Contributions** (as a bullet list in the paper):
   - A dense reward for CTM fine-tuning based on CTM's own clean-image estimate, written as potential-based shaping,
     so it keeps the optimal policy of the final-image reward (Sec. IV).
   - A reliability study: CTM's jump estimate predicts the final class from pure noise, the denoiser estimate does
     not (Sec. VI-B).
   - Controlled fine-tuning experiments with 3 seeds and fair cost accounting (network calls including the extra
     estimate calls): the dense reward learns faster, and the gain disappears with the unreliable estimate (Sec. VI-C).
   - A comparison at equal reward with recent baselines, and the finding that a held-out classifier alone does not
     catch reward hacking (Sec. VI-D, VI-E).

**Fig. 1:** overview diagram. Noise → 4 CTM jumps → image; at each state the clean estimate x̂₀ is scored by Q, and
the reward of a step is the change in Q. Draw it in the same style as the midterm deck.

## II. Related work (0.75 page)

Three short paragraphs, then one sentence on what is new.

- **Few-step generators.** EDM [Karras 2022], consistency models [Song 2023], CTM [Kim 2024]; the proposal's
  CMT, SCoT and GeoSPRINT in one sentence (they improve training or step choice, but do not use rewards).
- **RL and reward fine-tuning of diffusion models.** DDPO [Black 2024], DPOK [Fan 2023], RLCM [Oertell 2024];
  reward-gradient methods ReFL [Xu 2023] and DRaFT [Clark 2024]; FewStepRL [2611.08240] for few-step models.
- **Step-level (dense) rewards.** CoCA [Liao 2025], VARD [Dai 2025], DenseGRPO [Deng 2026], TempFlow-GRPO [2508.04324],
  and **SDPO [2411.11727], which also scores the predicted clean image in few-step models**. Name it clearly.
- **What we add:** not the idea of a dense reward itself, but a controlled test of *when* it helps (estimate
  reliability, with the `dense_blurry` control), a design that keeps the terminal reward's optimal policy, and fair
  cost accounting on a CTM.

## III. Background: consistency trajectory models (0.4 page)

- CTM learns G(x_t, t, s): from noise level t to any lower level s in one call. G(x_t, t, σ_min) is the clean-image
  estimate ("jump estimate"). The network also gives the denoiser g(x_t, t, t), the blurry average estimate that EDM uses.
- γ-sampling: jump to a level s below the next level, then add fresh noise. γ = 0 is deterministic; γ > 0 makes
  each jump random, which RL needs (a policy with a log-probability).
- One equation for the γ-sampling step, one for σ_min = 0.002 and σ_max = 80.

## IV. Method (1.2 pages)

**A. Sampling as a decision process.** 4 jumps, γ = 0.5. The first 3 jumps are random, so each one is a Gaussian policy:
x_{k+1} ~ N(G_θ(x_k, t_k, s_k), std_k² I). The last jump has no noise, so it is not trained. It and the clean
estimate always use the original CTM.

**B. Rewards.** Q = ResNet-18 probability that the image is one of the 5 target classes. Φ_k = Q(x̂₀(x_k)).
- Terminal: only the last random jump gets Q(final image).
- Dense: r_k = Φ_{k+1} − Φ_k (proposal Eq. 1). The sum over a path is Q(final) − Φ_0, and Φ_0 does not depend on any
  action. So this is potential-based shaping [Ng 1999]: same optimal policy as the terminal reward. Write this as a
  short proof (3 lines).
- The cost term η·Cost of the proposal is the same for every path here, because the schedule is fixed. Say so; it
  matters only for the controller (Sec. VII).
- Dense with the blurry estimate (`dense_blurry`): the same formula, but Φ uses the denoiser output. A control for
  the reliability question.

**C. Training.** PPO with GAE (λ = 0.95), no critic: the baseline is the batch mean per step. LoRA rank 8 on the
U-Net convolutions, attention and time embeddings; adapters act only on the random jumps. Optional proximity term:
c·KL(π_θ || π_0) to the original CTM (c = 0.01).

**D. Cost accounting.** A dense rollout costs 2K − 1 = 7 network calls per path (jumps plus estimates), a terminal one
4. We compare methods by training network calls, not by epochs.

**Algorithm 1 (optional, if space):** one training epoch in 8 lines.

## V. Experimental setup (0.7 page)

- **Model and data:** the authors' unconditional CTM on CIFAR-10 [Krizhevsky 2009], and the conditional one for the
  ceiling. Our wrapper reproduces the authors' FIDs within 0.03 (1 sentence; numbers in the appendix or a footnote).
- **Task:** the unconditional model should draw only 5 classes (airplane, automobile, bird, cat, frog), as in the
  midterm. We do not use the conditional model for training: its reward is already 0.87, above real images (0.85),
  so there is nothing to learn.
- **Reward and judge:** ResNet-18 for training; a held-out ViT-B/16 that training never sees, for evaluation.
- **Metrics:** reward, held-out ViT accuracy, FID-5k, precision and recall [Kynkäänniemi 2019] against the 5 target
  classes, class shares (balance), drift (KL to the original CTM), training network calls. Note: FID-5k on 5 classes
  is not comparable to the usual FID-50k numbers.
- **Settings:** 150 epochs × 500 paths, LR 3e-4, 3 seeds, chosen in a 40-epoch pilot. 2 × RTX 2080 Ti (main run) and
  one L40S (baselines).
- **Baselines:** original CTM; terminal reward (≈ DDPO/RLCM) and terminal + proximity (≈ DPOK); CoCA (its advantage
  formula, ported from the authors' code); ReFL/DRaFT (reward gradients, 2 learning rates); best-of-N sampling with
  N = 1…16 (no training); conditional CTM as a ceiling.

## VI. Results (2.7 pages)

**A. Reproduction** (2–3 sentences, no table, or a 2-row table): our FIDs vs the authors'. More calls barely change
CTM's FID (best at 2 calls), which is why the controller is not repeated on CTM (Sec. VII).
Source: `step-1-2-results/baselines.md`.

**B. Is the intermediate estimate reliable? (RQ1)**
- **Fig. 2:** agreement with the final class against noise level σ, jump estimate vs denoiser, conditional and
  unconditional (17 jumps). Source: `step-1-2-results/results_ctm/fig_reliability_ctm.png`, or redraw from
  `reliability.md`.
- Key numbers: σ = 80, unconditional: jump 72%, denoiser 10% (chance). EDM ODE end point (midterm): 58%.
- One sentence on γ: γ = 0.5 keeps most of the reward signal and a more informative first estimate (39/64/93%
  agreement at the 3 random jumps).

**C. Does the dense reward train faster? (RQ2)**
- **Table I:** main run, 3 seeds: reward, held-out accuracy, FID, precision, recall, class balance, drift, training
  calls. Source: `report_figures/comparison.md` (first 6 rows).
- **Fig. 3:** reward against training network calls. Source: `report_figures/reward_vs_calls.png` (main-run curves
  only, or the 3c curves; do not mix machines in one plot).
- Text: dense reaches reward 0.7 at 458k calls vs 594k for terminal (81 vs 133 epochs), and is the only method above
  0.85. `dense_blurry` needs 721k: no gain without a reliable estimate. Source: `report_figures/speed.md`.

**D. Quality at equal reward** `[3c]`
- **Fig. 4 (main figure of the paper):** FID against reward along training, one line per method, with best-of-N and
  the ceiling. Source: `results_ctm/frontier/frontier.png`.
- **Table II:** FID and recall at reward 0.7 and 0.8 for each method. Source: `frontier.md`.
- Text depends on the result. If dense lies on or below terminal: "faster at no cost in quality". If above:
  "faster, but each reward point costs more FID". Write both versions now, keep one.
- Also: the end-of-training FID rises with reward for every PPO run. Most of the loss is a class shift (airplane,
  frog and bird gain; automobile and cat do not), plus a stylised look.

**E. Comparison with other methods**
- CoCA and ReFL learn faster than any PPO run but over-optimise: reward above the ceiling (0.92), FID 73–240, recall
  falls, classes collapse (ReFL at LR 1e-4: 95% frogs).
- **The held-out ViT does not catch this (0.98–0.995).** FID, recall and class balance do. A useful lesson for
  others: a second classifier is not enough to detect reward hacking.
- Best-of-4 reaches reward 0.91 with FID 9.4, better than every fine-tuned model, but it needs the reward model and 4
  samples for every image at sampling time. Fine-tuning moves this cost into training. Say this openly.
- **Fig. 5:** a sample grid, 4 small panels: original CTM, terminal, dense, ReFL (hacked). Source: the `samples.png`
  files.

## VII. Earlier stage: a step-size controller on EDM (0.5 page)

The proposal's second question (choosing the step sizes). Done for the midterm on EDM. Summary from
`docs/04_edm_stage.md`:
- The schedule matters a lot without RL (3 calls: 21% to 87% held-out accuracy).
- The learned PPO controller **ties** with the best of 226 fixed schedules, but finds it from the reward alone, and
  the cost weight η moves it along the quality–calls curve.
- Why it is not repeated on CTM: CTM's FID barely changes between 1 and 8 calls (Sec. VI-A), so there is little to gain.
- **Table III (small):** η, calls, accuracy, FID for 2–3 settings.
- Do not repeat the midterm's "clear win" claim (step 6 never ran).

## VIII. Discussion and limitations (0.6 page)

- Dense rewards help when the estimate is reliable; CTM's jump estimate is, the denoiser is not. This is a
  property of the model, so it can be checked before training (cheap test from Sec. VI-B).
- Limits: one dataset (CIFAR-10, 32×32); one simple reward (a classifier); FID-5k on 5 classes; 3c has one seed;
  best-of-N is still better in quality.
- **Changes from the proposal, in one honest paragraph:** ImageNet 64×64 was not feasible with our GPUs; the
  controller part was done on EDM, not CTM (reason above); the cost term is constant in the fine-tuning setup.

## IX. Conclusion (0.3 page)

3–4 sentences: what we did, the main finding (dense rewards speed up CTM fine-tuning when the estimate is reliable),
the 3c result in one clause, and one future direction (for example, a stronger reward model, or learning the
schedule and the jumps together).

## References (about 20)

Proposal [1]–[16], plus: SDPO, TempFlow-GRPO, FewStepRL, DPOK, ReFL, DRaFT, LoRA [Hu 2022], PPO [Schulman 2017], GAE
[Schulman 2016], potential-based shaping [Ng 1999], the ViT judge model and the ResNet-18 reward model (Hugging Face
links). Check every arXiv number before submitting.

---

## Writing style (for all four of us)

- Short sentences. One idea per sentence. Use "we".
- Define a term once, then use the same word everywhere: "jump estimate", "denoiser estimate", "dense reward",
  "terminal reward", "network calls". Do not switch to synonyms.
- Every number with its unit and its spread: "0.888 ± 0.007 (3 seeds)".
- Say "faster" when we mean faster. Say "better" only when it is better at equal reward or equal cost.
- Each figure caption says what to look at: "Dense (green) reaches 0.7 with 23% fewer calls."
- No claim without a number or a citation next to it.

## Timeline

| Date | What |
|---|---|
| 19 Dec | Assign sections; Overleaf project from the proposal template; Fig. 1 |
| 19–21 Dec | Sections I–V and VII written; Fig. 2, 3, 5 and Table I in place |
| 20–21 Dec | Step 3c results arrive → Fig. 4, Table II, VI-D |
| 22 Dec | Discussion, conclusion, abstract; full draft |
| 23 Dec | Everyone reads the whole paper once; cut to 8 pages |
| 24 Dec | Final check (references, figure numbers, page limit); submit a day early |
