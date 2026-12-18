# LoRA fine-tuning

Made by `experiments/train_lora.py table`. Mean ± standard deviation over seeds. FID, precision and recall against the 5 target classes.

| Run | Seeds | Reward | Held-out accuracy | FID-5k | Precision | Recall | Training calls | Training seconds |
|---|---|---|---|---|---|---|---|---|
| base | 1 | 0.467 | 0.477 | 23.7 | 0.541 | 0.632 | 0 | 0 |
| dense | 1 | 0.505 | 0.515 | 20.3 | 0.559 | 0.625 | 254375 | 883 |
| dense_prox | 1 | 0.492 | 0.502 | 21.3 | 0.551 | 0.637 | 318000 | 883 |
| terminal | 1 | 0.473 | 0.481 | 23.2 | 0.542 | 0.632 | 199875 | 697 |
| terminal_prox | 1 | 0.472 | 0.481 | 23.3 | 0.542 | 0.633 | 259750 | 913 |
