# CTM baselines (no RL)

Made by `experiments/ctm_baselines.py table`.

| Model | NFE | FID | Authors' FID | Precision | Recall | s per 1,000 images |
|---|---|---|---|---|---|---|
| cond | 1 | 1.75 | 1.726 | 0.698 | 0.647 | 1.4 |
| cond | 2 | 1.62 | 1.616 | 0.694 | 0.657 | 2.9 |
| cond | 4 | 1.79 | - | 0.695 | 0.659 | 6.6 |
| cond | 8 | 2.13 | - | 0.697 | 0.654 | 13.5 |
| uncond | 1 | 1.93 | 1.937 | 0.690 | 0.660 | 1.4 |
| uncond | 2 | 1.86 | 1.877 | 0.691 | 0.652 | 2.8 |
| uncond | 4 | 1.86 | 1.86 | 0.716 | 0.629 | 5.6 |
| uncond | 8 | 1.96 | - | 0.744 | 0.596 | 11.3 |

Generated images per row: [50000]. Precision/recall use 10,000 of them against 10,000 real images.

5 target classes, the setup of the midterm:

| NFE | P(target), reward | Held-out accuracy | FID-5k | Precision | Recall |
|---|---|---|---|---|---|
| real | 0.848 | 98.8 % | - | - | - |
| 1 | 0.868 | 96.5 % | 7.27 | 0.702 | 0.638 |
| 2 | 0.870 | 96.9 % | 7.12 | 0.683 | 0.662 |
| 4 | 0.868 | 96.8 % | 7.33 | 0.675 | 0.660 |
| 8 | 0.857 | 96.2 % | 7.61 | 0.692 | 0.647 |

All 5 rows with an authors' value are within 0.15 FID of it.
