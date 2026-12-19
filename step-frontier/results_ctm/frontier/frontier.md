# Reward against quality along training

Made by `experiments/eval_frontier.py table`. Each run is evaluated at its snapshots (5000 images, fixed noise). A cell is the value where the run first reaches the reward in the column, interpolated between snapshots; mean ± std over the seeds that reach it (their number in brackets when not all do); - if none does. Epoch 0 is the original CTM.

## FID-5k at equal reward (lower is better)

| Run | Seeds | reward 0.6 | reward 0.7 | reward 0.75 | reward 0.8 | reward 0.85 |
|---|---|---|---|---|---|---|
| coca | 1 | 16.4 | 16.4 | 18.6 | 22.8 | 28.6 |
| dense | 1 | 16.2 | 17.1 | 19.5 | 25.7 | 35.2 |
| dense_blurry | 1 | 15.8 | 15.4 | 17.9 | - | - |
| dense_prox | 1 | 15.9 | 15.5 | 17.0 | 21.6 | 32.8 |
| refl_lr1e-5 | 1 | 16.4 | - | - | - | - |
| refl_lr3e-5 | 1 | 16.4 | 15.8 | 17.2 | 23.5 | 32.6 |
| terminal | 1 | 15.9 | 15.4 | - | - | - |
| terminal_prox | 1 | 15.4 | - | - | - | - |

## Recall at equal reward (higher is better)

| Run | Seeds | reward 0.6 | reward 0.7 | reward 0.75 | reward 0.8 | reward 0.85 |
|---|---|---|---|---|---|---|
| coca | 1 | 0.637 | 0.631 | 0.627 | 0.623 | 0.620 |
| dense | 1 | 0.624 | 0.627 | 0.625 | 0.623 | 0.629 |
| dense_blurry | 1 | 0.637 | 0.644 | 0.646 | - | - |
| dense_prox | 1 | 0.639 | 0.642 | 0.640 | 0.632 | 0.614 |
| refl_lr1e-5 | 1 | 0.639 | - | - | - | - |
| refl_lr3e-5 | 1 | 0.644 | 0.629 | 0.625 | 0.595 | 0.549 |
| terminal | 1 | 0.636 | 0.631 | - | - | - |
| terminal_prox | 1 | 0.639 | - | - | - | - |

## Training network calls (thousands) to reach the reward

| Run | Seeds | reward 0.6 | reward 0.7 | reward 0.75 | reward 0.8 | reward 0.85 |
|---|---|---|---|---|---|---|
| coca | 1 | 207 | 289 | 331 | 382 | 438 |
| dense | 1 | 290 | 447 | 513 | 589 | 670 |
| dense_blurry | 1 | 568 | 776 | 854 | - | - |
| dense_prox | 1 | 407 | 600 | 702 | 832 | 1081 |
| refl_lr1e-5 | 1 | 254 | - | - | - | - |
| refl_lr3e-5 | 1 | 82 | 108 | 121 | 132 | 145 |
| terminal | 1 | 440 | 600 | - | - | - |
| terminal_prox | 1 | 646 | - | - | - | - |
