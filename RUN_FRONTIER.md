# Reward against quality along training on one GPU (L40S, 48 GB), then stop

For you running the last experiment of the project. This file is all you need. Thank you again for the GPU time!

**Your job:** update the code, run one script, check its output, send the results to Shayan, and wait.
**Not your job:** any other script in this repository, or other settings.

**Why:** each method now trains again from the start, but keeps its adapter every few epochs. The script then
evaluates every saved adapter (reward, FID and others). This lets us compare methods **at the same reward** instead of
only where they stopped. One seed per method.

The script has three parts, in order of priority. If time runs short, part 1 matters most and part 3 least.

| Part | What it does | Time on one L40S (estimate) |
|---|---|---|
| 1 | Original model; 3 PPO trainings (terminal, dense, CoCA) at once; then 30 evaluations | ~1.5 h |
| 2 | 2 reward-gradient (ReFL) trainings, one after the other; then 30 evaluations | ~1 h |
| 3 | 3 more PPO trainings (dense_prox, terminal_prox, dense_blurry) at once; then 30 evaluations | ~1.5 h |

Total: **about 4 hours**. The PPO and ReFL training times come from your last run (CoCA ~52 min, ReFL ~17 min). One
evaluation is estimated at 1–1.5 min, so the total may differ by about ±30 %.

| Resource | Needed |
|---|---|
| GPU memory | ~30 GB at the peak, as last time. The script picks how many jobs run at once from the free memory. |
| Disk | ~1 GB more than last time (90 saved adapters of ~5 MB, logs) |
| RAM | ~32 GB, as last time |

## Rules

1. Run everything from the repository root.
2. Do not change the code or the settings. The only allowed changes are the ones under "Problems".
3. Do not commit or push. Shayan does all git operations.
4. If a check fails, stop and report it. Do not work around it.

---

## 0. Setup

Use the same folder and `.venv` as for the extra baselines. Keep `results_ctm/baselines_extra/`: the new plots read
its `references/references.json`. Get the new code:

```bash
cd rl-ctm-step-controller
git pull
ls experiments/run_frontier.sh experiments/eval_frontier.py      # both must exist
```

Over SSH, work inside `tmux` (or `screen`), so a lost connection does not stop the run.

(A new machine instead: do "0. Setup" of `RUN_BASELINES_EXTRA.md` first. The plots then lack the best-of-N lines; this is fine.)

## 1. Run

```bash
bash experiments/run_frontier.sh all
```

It runs parts 1, 2 and 3 one after the other. If it is interrupted, run the same command again: finished trainings
and evaluations are skipped, and interrupted trainings continue from their last checkpoint.

If the GPU is only available for a short time, run the parts separately, in this order:

```bash
bash experiments/run_frontier.sh 1
bash experiments/run_frontier.sh 2
bash experiments/run_frontier.sh 3
```

To follow the progress, in a second terminal: `tail -f results_ctm/frontier/logs/*.log`

## 2. Check

All results are in `results_ctm/frontier/`.

- [ ] The script printed no `FAILED` line.
- [ ] `base.json` exists.
- [ ] Every run folder (`terminal_s0`, `dense_s0`, `coca_s0`, `refl_lr3e-5_s0`, `refl_lr1e-5_s0`, `dense_prox_s0`,
      `terminal_prox_s0`, `dense_blurry_s0`) has `final.json` and `snaps/eval.json`.
- [ ] `frontier.md` has three tables, each with one row per run, and `frontier.png` exists.

There are no right or wrong numbers. A method that does not learn, or gets worse, is a valid result: report it as it is.

---

# 🛑 STOP HERE

**Do not run anything else** unless Shayan asks for it. For a second seed, the command is
`SEEDS=1 bash experiments/run_frontier.sh all` (another ~4 h); results go to the same folder.

---

## 3. Report

```bash
tar czf frontier.tar.gz --exclude='checkpoint.*' --exclude='e[0-9]*.pt' results_ctm/frontier
```

Send `frontier.tar.gz` (about 50 MB) to Shayan with this message filled in, then **wait for a reply**:

```text
Frontier report
GPU:                      (name, memory)
Part 1:                   finished yes / no     run time:
Part 2:                   finished yes / no     run time:
Part 3:                   finished yes / no     run time:
Runs with FAILED (name), if any:
Anything unusual (errors, restarts, changes from "Problems"):
```

Also paste `frontier.md`.

## Problems

| Problem | What to do |
|---|---|
| `no CUDA GPU found` | Torch does not see the GPU. Check the `.venv` is the one from last time. |
| Out of memory | Close other GPU jobs, then run the same command again. Still failing: put `SLOTS=1` in front of the command (one job at a time; parts 1 and 3 then take about twice as long), and say so in the report. |
| `WARNING: less than 30 GB free` | Someone else is using the GPU. Wait until it is free, or run only part 1 with `SLOTS=1` and say so. |
| Short on time | Run the parts separately (see "Run") and stop after any of them: each part ends with a table of everything finished so far. Send what you have, and say so. |
| `weights are not finite` | Do not retry that run. Let the others finish, and report it with its log. |
| Any other `FAILED` | Run the same command once more (finished work is skipped). If it fails again, report the log from `results_ctm/frontier/logs/`. |
| Another GPU should be used | Put `GPU=1` (its number) in front of the command. |
