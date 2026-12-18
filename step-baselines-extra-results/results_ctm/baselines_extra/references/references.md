# Reference points (no training)

Made by `experiments/reference_baselines.py table`. 5000 images per row; reward = P(any of the 5 classes); FID, precision and recall against the 5 target classes.

| Method | Sampler | N | Network calls / image | Reward calls / image | Reward | Held-out accuracy | FID-5k | Precision | Recall |
|---|---|---|---|---|---|---|---|---|---|
| best of N | 1jump | 1 | 1 | 0 | 0.467 | 0.481 | 22.9 | 0.529 | 0.658 |
| best of N | 1jump | 2 | 2 | 2 | 0.712 | 0.722 | 10.5 | 0.615 | 0.658 |
| best of N | 1jump | 4 | 4 | 4 | 0.908 | 0.908 | 9.4 | 0.686 | 0.623 |
| best of N | 1jump | 8 | 8 | 8 | 0.989 | 0.989 | 17.5 | 0.707 | 0.584 |
| best of N | 1jump | 16 | 16 | 16 | 0.999 | 1.000 | 27.2 | 0.712 | 0.499 |
| best of N | 4jump | 1 | 4 | 0 | 0.473 | 0.482 | 23.1 | 0.546 | 0.644 |
| best of N | 4jump | 2 | 8 | 2 | 0.721 | 0.731 | 10.7 | 0.636 | 0.648 |
| best of N | 4jump | 4 | 16 | 4 | 0.913 | 0.918 | 9.0 | 0.689 | 0.625 |
| best of N | 4jump | 8 | 32 | 8 | 0.990 | 0.990 | 15.8 | 0.720 | 0.572 |
| conditional CTM (ceiling) | 1jump | 1 | 1 | 0 | 0.919 | 0.981 | 7.2 | 0.693 | 0.636 |
| conditional CTM (ceiling) | 4jump | 1 | 4 | 0 | 0.922 | 0.982 | 7.3 | 0.679 | 0.658 |

best_of with N = 1 is the original unconditional CTM. The ceiling row uses no reward model.
