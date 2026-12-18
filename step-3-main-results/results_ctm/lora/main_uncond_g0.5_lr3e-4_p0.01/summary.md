# LoRA fine-tuning

Made by `experiments/train_lora.py table`. Mean ± standard deviation over seeds. FID, precision and recall against the 5 target classes.

| Run | Seeds | Reward | Held-out accuracy | FID-5k | Precision | Recall | Training calls | Training seconds | Drift (KL to original) |
|---|---|---|---|---|---|---|---|---|---|
| base | 1 | 0.467 | 0.477 | 23.7 | 0.541 | 0.632 | 0 | 0 | - |
| dense | 3 | 0.888 ± 0.007 | 0.893 ± 0.008 | 33.9 ± 3.0 | 0.652 ± 0.014 | 0.644 ± 0.019 | 846500 ± 4379 | 3048 ± 287 | 38.78 ± 6.86 |
| dense_blurry | 3 | 0.791 ± 0.032 | 0.801 ± 0.032 | 20.9 ± 5.7 | 0.632 ± 0.017 | 0.651 ± 0.005 | 886875 ± 3257 | 3104 ± 328 | 15.67 ± 0.92 |
| dense_prox | 3 | 0.850 ± 0.009 | 0.860 ± 0.010 | 25.5 ± 2.9 | 0.659 ± 0.022 | 0.638 ± 0.016 | 1096125 ± 7797 | 3028 ± 309 | 6.58 ± 0.62 |
| terminal | 3 | 0.755 ± 0.025 | 0.766 ± 0.023 | 18.5 ± 4.3 | 0.644 ± 0.012 | 0.637 ± 0.010 | 668458 ± 2742 | 2712 ± 280 | 13.36 ± 1.91 |
| terminal_prox | 3 | 0.687 ± 0.024 | 0.698 ± 0.024 | 15.4 ± 1.7 | 0.613 ± 0.007 | 0.647 ± 0.009 | 896292 ± 7247 | 2883 ± 237 | 4.50 ± 0.83 |
