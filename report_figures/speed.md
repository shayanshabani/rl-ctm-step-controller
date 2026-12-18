# Training cost to reach a reward

From the fixed-noise evaluation during training (500 images every 10 epochs), linear between evaluations. Thousands of training network calls (epochs in brackets), mean over the seeds that reach the level; (k/n) when only k of n seeds do; - when none does. CoCA and ReFL ran on another GPU, whose fixed noise gave 0.45 at epoch 0 instead of 0.49.

| Method | reward 0.6 | reward 0.7 | reward 0.75 | reward 0.8 | reward 0.85 |
|---|---|---|---|---|---|
| PPO, terminal reward | 400 (89) | 594 (133) | 647 (145) (2/3) | - | - |
| PPO, terminal + prox | 597 (100) | 845 (141) (2/3) | - | - | - |
| PPO, dense reward (ours) | 274 (48) | 458 (81) | 518 (91) | 606 (107) | 737 (130) |
| PPO, dense + prox (ours) | 386 (53) | 605 (83) | 707 (97) | 826 (114) | 991 (137) (1/3) |
| PPO, dense with blurry estimate | 500 (84) | 721 (122) | 804 (136) | 876 (148) (2/3) | - |
| PPO, CoCA credit assignment | 201 (35) | 269 (47) | 307 (53) | 350 (61) | 404 (70) |
| ReFL / DRaFT, lr 3e-5 | 89 (44) | 113 (57) | 124 (62) | 135 (67) | 147 (73) |
| ReFL / DRaFT, lr 1e-4 | 27 (13) | 35 (18) | 39 (20) | 44 (22) | 49 (24) |
