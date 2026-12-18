# LoRA fine-tuning

Made by `experiments/train_lora.py table`. Mean ± standard deviation over seeds. FID, precision and recall against the 5 target classes.

| Run | Seeds | Reward | Held-out accuracy | FID-5k | Precision | Recall | Training calls | Training seconds |
|---|---|---|---|---|---|---|---|---|
| base | 1 | 0.467 | 0.477 | 23.7 | 0.541 | 0.632 | 0 | 0 |
| dense | 1 | 0.565 | 0.575 | 16.8 | 0.597 | 0.616 | 230625 | 765 |
| dense_prox | 1 | 0.540 | 0.551 | 18.1 | 0.579 | 0.628 | 293875 | 768 |
| terminal | 1 | 0.490 | 0.497 | 21.9 | 0.552 | 0.635 | 185250 | 628 |
| terminal_prox | 1 | 0.490 | 0.497 | 21.8 | 0.552 | 0.634 | 246250 | 837 |
