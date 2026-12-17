# RL-CTM midterm — presenter script

Slides: `presentation/RL-CTM_midterm.pdf` (23 slides in the talk, then 4 backup slides). Planned length: about 24 minutes. The same text is in the PowerPoint speaker notes.

**If you have only 15 minutes:** give the background (slides 2–7) in about 4 minutes, skip slide 3 (say its one line on slide 2), slide 13 (ablation) and slide 14 (learning curves; give the one-line result on slide 12), and slide 16 (one rollout), and on slides 19–20 (follow-ups, robustness) read only the titles.

**Delivery tips:** tell the background as one story: diffusion is slow, consistency models are fast but rigid, CTM can jump anywhere, so someone has to choose the jumps. Slide 11 (RQ1) carries the argument for CTM: point at the gap between the blue and orange lines at the left. On slide 6, say the 3-call range once and slowly. On slide 12, point at the learned dots sitting on the grey line, and say that the grey line was picked with the judge. On slide 15, point at one fixed/learned pair and read both labels aloud. Keep the "not supported" column on slide 21 visible while answering questions. Slides 24–27 come after Questions: related work, key equations and a backup sample figure, shown only if asked.

---

## Slide 1 — Title  
*~0.5 min (ends at ~0.5 min)*

Hello, we are Team 1. Our project is RL-CTM: can dense, step-by-step rewards help a few-step generative sampler decide where to step? In this midterm talk we show the formulation, a step-size controller trained with PPO on a strong pretrained diffusion model, what it gains over fixed schedules, and what we learned about dense rewards.

## Slide 2 — Diffusion  
*~1.0 min (ends at ~1.5 min)*

We start from diffusion models. Training is simple: take an image, add Gaussian noise of strength sigma, and teach a network D to recover the clean image. Its guess is what we call x-hat-zero. To generate, we start from pure noise at sigma 80 and follow the probability-flow ODE down to zero, which only needs the denoiser. The bottom row shows such a path. The catch is cost: every evaluation of the network is one call, and solving the ODE accurately takes many, 35 for EDM on CIFAR-10.

## Slide 3 — Cost of speed  
*~0.8 min (ends at ~2.3 min)*

What if we take fewer, bigger steps? One sampler step guesses the clean image and moves toward it. With one call, the guess is the average of every image that fits the noise, a blur, and a held-out classifier finds the class 29 percent of the time. With three calls it is 87, with ten 96. There are two ways out: a network that can jump far accurately, and choosing the jumps well. Our project combines them.

## Slide 4 — Consistency models  
*~0.8 min (ends at ~3.1 min)*

Consistency models take the first route. They learn a function f that maps any point of an ODE path straight to its end, so one call from noise gives an image. For more steps they denoise fully, add fresh noise and denoise again. But re-noising throws the path away, extra steps help little, and the model cannot stop at an intermediate noise level, so there is no step to choose.

## Slide 5 — CTM  
*~1.0 min (ends at ~4.1 min)*

Consistency trajectory models fix this. One network G jumps from any time t to any earlier time s. Jumping to zero is a consistency model; a tiny jump is a diffusion step. The gamma knob decides how much fresh noise to add after a jump. Two things matter for us: every state comes with a sharp, cheap guess of the final image, x-hat-zero equals G of x-t, t, zero; and the sampler has real decisions: where to jump and how much to re-noise.

## Slide 6 — All fixed schedules  
*~1.0 min (ends at ~5.1 min)*

How much do these decisions matter? Before any RL, we measured every fixed schedule: all 226 ways to reach the end with steps of 1, 2, 4, 8 or 10 levels, where the final jump to the clean level may be shorter because it stops at zero. At three network calls the held-out accuracy goes from 21 to 87 percent depending only on where the steps go. Ten steps reach 96 percent. So there is a lot to gain at two to five calls, and the black line is the strongest possible fixed baseline: we picked it using the held-out judge itself.

## Slide 7 — RL and our idea  
*~0.9 min (ends at ~6.0 min)*

Who makes these decisions today? Usually a fixed rule: EDM's schedule, or one schedule optimised for a model, as in Align Your Steps, the same for every image. RL has been used for diffusion, but mainly to fine-tune the generator's weights with a reward on the final image, as in DDPO and DPOK. In language models, process rewards that score each step help credit assignment. Our idea combines these: keep the generator fixed, learn a small policy that picks every jump, and reward every step by how good the current guess looks.

## Slide 8 — MDP  
*~1.1 min (ends at ~7.1 min)*

Formally, sampling is an MDP. The state is the noisy image, its noise level and the target class. The action is how many noise levels to skip, and optionally gamma. The transition is one network call, and the episode ends at sigma zero after K calls, which is the NFE. The terminal reward is the classifier's probability of the target class on the final image minus eta per call. Our dense, or process, reward instead pays every step the change in the score of the current guess x-hat-zero.

## Slide 9 — Shaping and RQs  
*~1.0 min (ends at ~8.1 min)*

Why is the dense reward safe? Add it up along a path and the score terms cancel in pairs: what is left is the final score minus the score of the start, and no action changes the start. That is potential-based shaping, so both rewards have the same best policy. The dense one can only make learning faster or more stable, and only if the score of x-hat-zero is informative early. That gives our four questions: reliability, dense versus terminal, learned versus fixed schedules, and reward hacking.

## Slide 10 — Setup  
*~1.2 min (ends at ~9.3 min)*

Our generator is the pretrained EDM network for CIFAR-10 from NVIDIA, the same network CTM is distilled from. We use ten Karras noise levels from sigma 80 to 0.002, and the deterministic jump between levels shown here. The task is a target class out of five, given to the conditional model as its label. The reward is a ResNet-18's probability of the target class. The policy sees pooled U-Net features and picks the step size, and optionally gamma. We evaluate with a ViT that the controller never sees, and with FID, precision and recall against the five classes. Every configuration has three seeds. The picture shows one three-step path: the state and its clean estimate at each step.

## Slide 11 — RQ1: reliability  
*~1.4 min (ends at ~10.7 min)*

First question: can the intermediate clean estimate serve as a reward? We ran a thousand ten-step paths without RL and, at every state, asked whether the class of the clean estimate matches the class of the final image. EDM's own estimate, the orange line, is a blurry average early on: 31 percent agreement at sigma 80, and it becomes reliable only around sigma 1.5. That is the estimate our dense reward uses. The blue line instead solves the ODE from the same state to the end, which is what an ideal CTM returns in one call: 77 percent already at sigma 80. So a dense reward is only informative early if it uses a CTM-style estimate. That is the main motivation for moving to a real CTM.

## Slide 12 — RQ3: learned vs fixed  
*~1.5 min (ends at ~12.2 min)*

Now the controller. Each orange or blue dot is one trained policy, for three seeds and several step costs eta; grey is the best fixed schedule at each number of calls, re-measured on fresh samples. Run by run, we compare each policy with the best random mix of two fixed schedules that uses the same average number of calls, because a controller can also mix. The controller has higher held-out accuracy in 16 of 24 runs (median +0.4 points) and lower FID in 9 of 24 (median +0.4). So it ties with the best fixed schedule rather than beating it. That baseline is strong: it is the best of 226 schedules, picked with the held-out judge, and at four or more calls everything is close to the 95 percent ceiling. What the controller adds is that it finds this schedule from the reward alone, adapts it per class, and moves along the curve smoothly as eta changes. 2 of 24 learned-Δt runs settled on far fewer steps than their other seeds (dense, eta = 0.15: 1.0 NFE, 29%; dense, eta = 0.1: 2.6 NFE, 69%): below the best mix of fixed schedules in accuracy. What does it learn? At eta 0.1 the most common schedule, used for 22 percent of images, is effectively [4, 1, 1, 4], which is exactly the best fixed schedule with that many steps; in total it uses 24 different schedules. Within a class the choice is mostly the policy's sampling noise; between classes it is real (see the robustness slide). At eta = 0.15 it allocates steps by class: automobile → [4, 1, 1, 4] (63% of their images); airplane, bird, cat, frog → [10] (all of their images).

## Slide 13 — Ablation  
*~1.2 min (ends at ~13.4 min)*

The ablation, with eta 0.03. The fixed three-step schedule gets 53 percent. Learning the step size gets 94 percent with terminal reward and 94 with dense reward, and FID drops from 153 to about 30. Learning gamma alone does nothing: the policy keeps it near its starting value and the results equal the fixed schedule. Adding gamma to the step size does not help either. Terminal and dense rewards end at the same place.

## Slide 14 — RQ2: dense vs terminal  
*~1.0 min (ends at ~14.4 min)*

The learning curves, averaged over three seeds. Dense reward has a somewhat smaller advantage spread and reaches 95 percent of its final reward a little earlier, about 17 versus 21 epochs for the step-size controller, but both converge to the same reward at eta 0.03, as the shaping argument predicts. RQ1 explains why the gain is small: early in sampling, the denoiser's estimate has almost no class information, so the early dense terms are mostly noise. The right panel shows the downside at eta 0.1: over both high step costs, 2 of 6 dense runs stopped far too early, against 0 of 6 terminal runs. Noisy early rewards next to a large step cost make stopping look attractive.

## Slide 15 — Examples: fixed vs learned  
*~1.1 min (ends at ~15.5 min)*

To see what the numbers mean, we pushed the same starting noise through two samplers. Top row: the best four-call fixed schedule. Bottom row: the learned controller at eta 0.1. The label is what the held-out ViT says. Out of 1000 images, RL fixes 38 and breaks 17, so accuracy goes from 93 to 95 percent for a quarter of a call more. Be careful with this number: on 2,500 other images the same run is only 0.4 points ahead, which is not significant, so this sample is on the lucky side. Most fixes, 33 of 38, are paths whose last jump is shorter, two or three levels instead of four; the fixed schedule's final big jump leaves blur that the judge misreads. On the right, 34 images fail under both, and the two versions look almost the same: the object is decided after the first jump, so the later step sizes cannot change it.

## Slide 16 — Examples: a learned rollout  
*~1.0 min (ends at ~16.5 min)*

This is what the controller sees. Each column is the clean estimate before a network call. At sigma 80 it is a grey blur and the reward probability is near zero, so a dense reward has nothing to say at the first step. That is RQ1 in one picture. After the first big jump the object is visible, and the controller switches to small steps. The second car is already clear at sigma 1.5, and that path finishes in one jump with three calls instead of five. The last row fails: the layout already looks like a ship at sigma 4, and no later step changes that.

## Slide 17 — Examples: failure modes  
*~1.1 min (ends at ~17.6 min)*

Three ways it fails. Left: two seeds of the same dense-reward setting on the same noise. The collapsed seed learned to jump straight to the end for every frog, one call and zero frog accuracy, and uses three calls for the other classes. That is a local optimum of the step cost. Middle: on the conditional model the reward and the judge almost always agree; only 3 of 1000 samples have a confident reward and a wrong judge, and some of those look like judge mistakes. Right: on the unconditional model the controller returns grey blobs, and the ResNet still gives them up to 0.49 for the target class. That is the reward hacking we quantify on the next slide.

## Slide 18 — RQ4: reward hacking  
*~1.2 min (ends at ~18.8 min)*

When does the controller game the reward? On our small unconditional testbed, RL found noise images that the ResNet scores highly; the held-out judge and FID caught it. On the unconditional EDM, the step size cannot steer the class, and the controller learns to stop after one or two steps. The grey blobs it makes score higher under the ResNet than real three-step samples: reward 0.13 to 0.20, while held-out accuracy falls from 10 to 5 percent and FID rises from 189 to 383. That is reward hacking. With the conditional model, reward gains come with real gains in accuracy and FID. So every reward gain must be checked against a held-out judge and FID, and a weakly aligned reward needs a proximity term.

## Slide 19 — Follow-up  
*~1.5 min (ends at ~20.3 min)*

Three follow-up experiments. First: where does the learned policy's gain come from? We picked the best fixed schedule on one set of samples and scored it on another, once for all classes, once per class, and once per image after the fact. A schedule per class adds almost nothing from three calls on. Then we shuffled the learned policy's own schedules between images on the same noise. Within a class, accuracy does not change; across classes, it drops by up to two points. So the policy adapts per class, not per image, and that per-class adaptation is worth about as little as the table says. The per-image column is an optimistic ceiling: it picks the luckiest of many schedules for each image. Second: a better dense reward. Instead of scoring the one-call guess x-hat-zero, we score a four-jump ODE estimate of the final image. Early in sampling it agrees with the final class twice as often. It removes the collapse we saw with the plain dense reward and has the lowest advantage spread, but it converges more slowly at the high step cost and costs three extra calls per training step. It ties the terminal reward; it does not beat it. Third: a finer grid of 37 noise levels instead of 10. Fixed schedules gain only at two calls, where an even split of the grid beats the best 10-level pair by 12 points; from three calls on, the best 10-level schedule stays ahead. The learned policy uses the finer grid to buy quality with more calls: about 96 and a half percent and FID 21 at 8 calls, better than the best fixed mix at that budget in both accuracy and FID. One run at the high step cost is clearly worse, so the finer action space is also harder to learn.

## Slide 20 — Robustness  
*~1.5 min (ends at ~21.8 min)*

Two checks on how far these results hold. Left: every learned policy and its alternatives on the same starting noise, so the columns differ only in the schedule. Giving each image the schedule the policy chose for another image of the same class changes nothing, so within a class the variation is the policy's sampling noise. Giving it a schedule from another class costs up to two points, so the class information is real. Against the best fixed schedule on the same noise, the 10-level policies tie; the star marks significance. The one clear win is the 37-level policy at eta 0.01, plus 1.3 and plus 1.5 points. The controller itself is free: 0.2 percent of a network call. Right: we swapped the classifiers, training with the ViT as reward and judging with the ResNet. The ViT is confident early, so the controller stops at about three calls, and the ResNet judges it at or below the best fixed mix. So the learned schedule is fitted to its reward, and our tie with fixed schedules holds for our reward and judge, not for any pair.

## Slide 21 — Takeaways  
*~1.0 min (ends at ~22.8 min)*

What we can claim: the schedule matters a lot at a few steps; a PPO controller matches the best fixed schedule at the same budget, without seeing the judge, and at a high step cost splits its steps by class; the denoiser's estimate is not a useful early reward while an ODE-endpoint estimate is; dense and terminal reward reach the same optimum; and a misaligned reward gets gamed. What we cannot claim yet: anything about a trained CTM, dense rewards actually helping, large gains over a good fixed schedule, wall-clock gains, or gamma being useful.

## Slide 22 — Plan  
*~1.0 min (ends at ~23.8 min)*

The plan. Week 1: wrap the official CIFAR-10 CTM checkpoint in the same interface. Week 2: repeat the reliability study and dense versus terminal on CTM, where we expect the clean estimate to be informative early. Weeks 3 and 4: the controller on CTM against all fixed schedules, also in wall-clock time. Weeks 5 and 6: RL fine-tuning of the generator with LoRA and a proximity term. Week 7: full evaluation and report.

## Slide 23 — Questions  
*~0.4 min (ends at ~24.2 min)*

Thank you. We are happy to take questions.

## Slide 24 — Related work I  
*backup, after Questions*

Backup. Diffusion and few-step generation: DDPM, the probability-flow ODE, DDIM, EDM, DPM-Solver, progressive distillation, consistency models and CTM, and how each relates to our setup.

## Slide 25 — Related work II  
*backup, after Questions*

Backup. Schedule search (Watson et al., Align Your Steps), RL for diffusion (DDPO, DPOK, ReFL and DRaFT, Diffusion-DPO), process rewards, potential-based shaping, reward over-optimisation, and PPO with GAE.

## Slide 26 — Key equations  
*backup, after Questions*

Backup. The PPO objective, the GAE advantage, the Karras noise levels and FID, each with a one-line reading.

## Slide 27 — Samples  
*backup, after Questions*

Samples, six per class. On the left, the fixed three-step schedule: many images are blurry or the wrong class. The two learned controllers at four and five calls produce sharper images of the right class. On the right, the unconditional model: the controller cannot choose the class with the step size alone, stops after one or two steps and produces grey blobs, which the reward classifier still likes.

---

## Likely questions and short answers

**Q: Why EDM and not a CTM already?**  
EDM is the teacher CTM is distilled from, its checkpoints are public, and it lets us test the controller, the reward and the evaluation on a strong generator. The controller only calls the jump G(x_t, t, s) and the clean estimate, so moving to CTM changes one class. RQ1 shows why the move matters: a CTM's clean estimate is far more informative early than EDM's denoiser.

**Q: Your fixed-schedule FIDs (~22 at 10 steps) are far above EDM's published 1.8. Why?**  
We use 10 first-order (Euler) steps, not EDM's 35-call Heun sampler, and FID on 5,000 images of 5 classes against those classes, which is biased upwards compared with FID-50k. All methods are measured the same way.

**Q: So the controller does not beat a good fixed schedule?**  
On EDM, no: it ties. One schedule shape (a big first jump, then small steps) works for almost every image, so there is little to adapt. Finding that shape took us an exhaustive search over 226 schedules scored with the held-out judge; the controller finds it from the reward alone. Adaptivity should matter more on CTM, whose jumps can be long and whose errors depend on the image, and for rewards that differ more between images. Our follow-ups show that the policy adapts per class, and that a separate schedule per class is worth at most about one point.

**Q: Why does gamma do nothing?**  
With a deterministic teacher and our step set, re-noising neither helps nor hurts the classifier score much, so the gradient on gamma is close to zero and the policy keeps its initial value. In CTM, gamma is part of the sampler's own design and its jumps are much longer, so we will test it again there.

**Q: Why does the dense reward not help, when the theory says it lowers variance?**  
Shaping keeps the optimum, and the variance gain needs an informative potential. RQ1 shows EDM's denoiser estimate has little class information until sigma about 1.5, so early dense terms are mostly noise. With a CTM's ODE-endpoint estimate the potential is informative from the start. We tested a stand-in: scoring a 4-jump ODE estimate instead of x-hat-zero. It removed the collapses and lowered the advantage spread, but final quality only tied the terminal reward. On CTM that estimate costs one call instead of four.

**Q: What happened to the runs that stopped early?**  
Two runs at the high step costs (2.6 calls at eta 0.1, one call at eta 0.15) settled on short schedules and stayed there, while their sibling seeds found 4 or 2 calls. Both used the dense reward: early dense terms are mostly noise, so next to a large step cost, stopping looks attractive. They are local optima of the cost trade-off; we report them in the means instead of dropping them. With the 4-jump look-ahead reward, no run stopped early while its sibling seeds went on (0 of 9).

**Q: The learned schedules differ per image. Is that informed, or just the policy's sampling noise?**  
Mostly sampling noise within a class. We gave each image another image's learned schedule on the same noise: within the same class accuracy did not change (about 0 plus or minus half a point), across classes it fell by up to two points. Greedy and stochastic policies score the same. So the policy is informed about the class, not about the individual image.

**Q: Is the difference to the fixed schedule significant?**  
We tested it on the same starting noise, 2,500 images per seed, with an exact sign test. On the 10-level grid, no: every run is within about one point of the best fixed schedule, and only one seed is significant. On the 37-level grid at eta 0.01, yes: plus 1.3 and plus 1.5 points over the best fixed 8-call schedule, p below 0.01, with a better FID.

**Q: Does the result depend on which classifier is the reward?**  
Yes. With the ViT as reward and the ResNet as judge, the controller stops after about three calls, because the ViT is already confident there, and the ResNet puts it at or below the best fixed mix, six points below at eta 0.1. The learned schedule is fitted to its reward; the tie we report holds for our pair.

**Q: Why a held-out ViT?**  
So the controller cannot over-fit the judge. It catches over-fitting to the ResNet, but not off-manifold images, which is why we also report FID and precision.

**Q: Can you run a real CTM on your hardware?**  
Yes for CIFAR-10: the network has the same size as EDM's (about 56M parameters). EDM sampling with the controller already runs on our 11 GB RTX 2080 Ti cards; LoRA fine-tuning fits too.

