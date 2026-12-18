# LoRA fine-tuning

Made by `experiments/train_lora.py table`. Mean ± standard deviation over seeds. FID, precision and recall against the 5 target classes.

| Run | Seeds | Reward | Held-out accuracy | FID-5k | Precision | Recall | Training calls | Training seconds | Drift (KL to original) |
|---|---|---|---|---|---|---|---|---|---|
| coca | 3 | 0.974 ± 0.004 | 0.978 ± 0.004 | 73.0 ± 4.6 | 0.700 ± 0.016 | 0.520 ± 0.034 | 847292 ± 22625 | 3135 ± 97 | 100.58 ± 8.55 |
