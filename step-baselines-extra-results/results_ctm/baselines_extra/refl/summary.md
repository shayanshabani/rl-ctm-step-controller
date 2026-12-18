# LoRA fine-tuning

Made by `experiments/train_lora.py table`. Mean ± standard deviation over seeds. FID, precision and recall against the 5 target classes.

| Run | Seeds | Reward | Held-out accuracy | FID-5k | Precision | Recall | Training calls | Training seconds | Drift (KL to original) |
|---|---|---|---|---|---|---|---|---|---|
| refl_lr1e-4 | 3 | 0.999 ± 0.000 | 0.995 ± 0.002 | 239.5 ± 14.2 | 0.288 ± 0.034 | 0.017 ± 0.005 | 300000 ± 0 | 1084 ± 143 | 2766.32 ± 147.66 |
| refl_lr3e-5 | 3 | 0.987 ± 0.000 | 0.977 ± 0.002 | 133.1 ± 5.4 | 0.368 ± 0.026 | 0.115 ± 0.024 | 300000 ± 0 | 1012 ± 19 | 2425.02 ± 171.71 |
