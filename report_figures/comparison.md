# Step 3: all methods

Mean ± std over seeds; 5000 images each, against the 5 target classes. Reward = P(any of the 5 classes) under the ResNet-18 that trains; held-out ViT = share the ViT judge puts in the 5 classes. Class balance: normalised entropy of the judge's class shares among the 5 (1 = equal). Drift: KL of the tuned jumps to the original CTM, last 5 epochs. Calls: network calls per image when sampling; reward calls: classifier calls per image when sampling.

| Method | Seeds | Reward | Held-out ViT | FID-5k | Precision | Recall | Class balance | Drift | Calls | Reward calls | Training calls (k) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original CTM (4 jumps) | 1 | 0.467 | 0.477 | 23.7 | 0.541 | 0.632 | 1.00 | - | 4 | 0 | 0 |
| PPO, terminal reward | 3 | 0.755 ± 0.025 | 0.766 ± 0.023 | 18.5 ± 4.3 | 0.644 ± 0.012 | 0.637 ± 0.010 | 0.95 ± 0.02 | 13.4 ± 1.9 | 4 | 0 | 668 ± 3 |
| PPO, terminal + prox | 3 | 0.687 ± 0.024 | 0.698 ± 0.024 | 15.4 ± 1.7 | 0.613 ± 0.007 | 0.647 ± 0.009 | 0.98 ± 0.01 | 4.5 ± 0.8 | 4 | 0 | 896 ± 7 |
| PPO, dense reward (ours) | 3 | 0.888 ± 0.007 | 0.893 ± 0.008 | 33.9 ± 3.0 | 0.652 ± 0.014 | 0.644 ± 0.019 | 0.91 ± 0.01 | 38.8 ± 6.9 | 4 | 0 | 846 ± 4 |
| PPO, dense + prox (ours) | 3 | 0.850 ± 0.009 | 0.860 ± 0.010 | 25.5 ± 2.9 | 0.659 ± 0.022 | 0.638 ± 0.016 | 0.93 ± 0.01 | 6.6 ± 0.6 | 4 | 0 | 1096 ± 8 |
| PPO, dense with blurry estimate | 3 | 0.791 ± 0.032 | 0.801 ± 0.032 | 20.9 ± 5.7 | 0.632 ± 0.017 | 0.651 ± 0.005 | 0.95 ± 0.02 | 15.7 ± 0.9 | 4 | 0 | 887 ± 3 |
| PPO, CoCA credit assignment | 3 | 0.974 ± 0.004 | 0.978 ± 0.004 | 73.0 ± 4.6 | 0.700 ± 0.016 | 0.520 ± 0.034 | 0.72 ± 0.03 | 100.6 ± 8.5 | 4 | 0 | 847 ± 23 |
| ReFL / DRaFT, lr 3e-5 | 3 | 0.987 ± 0.000 | 0.977 ± 0.002 | 133.1 ± 5.4 | 0.368 ± 0.026 | 0.115 ± 0.024 | 0.54 ± 0.02 | 2425.0 ± 171.7 | 4 | 0 | 300 ± 0 |
| ReFL / DRaFT, lr 1e-4 | 3 | 0.999 ± 0.000 | 0.995 ± 0.002 | 239.5 ± 14.2 | 0.288 ± 0.034 | 0.017 ± 0.005 | 0.15 ± 0.01 | 2766.3 ± 147.7 | 4 | 0 | 300 ± 0 |
| best of 1 (1jump) | - | 0.467 | 0.481 | 22.9 | 0.529 | 0.658 | 1.00 | - | 1 | 0 | 0 |
| best of 2 (1jump) | - | 0.712 | 0.722 | 10.5 | 0.615 | 0.658 | 0.99 | - | 2 | 2 | 0 |
| best of 4 (1jump) | - | 0.908 | 0.908 | 9.4 | 0.686 | 0.623 | 0.97 | - | 4 | 4 | 0 |
| best of 8 (1jump) | - | 0.989 | 0.989 | 17.5 | 0.707 | 0.584 | 0.92 | - | 8 | 8 | 0 |
| best of 16 (1jump) | - | 0.999 | 1.000 | 27.2 | 0.712 | 0.499 | 0.87 | - | 16 | 16 | 0 |
| best of 1 (4jump) | - | 0.473 | 0.482 | 23.1 | 0.546 | 0.644 | 1.00 | - | 4 | 0 | 0 |
| best of 2 (4jump) | - | 0.721 | 0.731 | 10.7 | 0.636 | 0.648 | 1.00 | - | 8 | 2 | 0 |
| best of 4 (4jump) | - | 0.913 | 0.918 | 9.0 | 0.689 | 0.625 | 0.98 | - | 16 | 4 | 0 |
| best of 8 (4jump) | - | 0.990 | 0.990 | 15.8 | 0.720 | 0.572 | 0.94 | - | 32 | 8 | 0 |
| conditional CTM, ceiling (1jump) | - | 0.919 | 0.981 | 7.2 | 0.693 | 0.636 | 1.00 | - | 1 | 0 | 0 |
| conditional CTM, ceiling (4jump) | - | 0.922 | 0.982 | 7.3 | 0.679 | 0.658 | 1.00 | - | 4 | 0 | 0 |
