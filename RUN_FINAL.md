# The final run on one GPU (L40S, 48 GB), then stop

For you running the last experiment of the project. This file is all you need. Thank you, this is really the last one!

**Your job:** update the code, run one script, check its output, send the results to Shayan.
**Not your job:** any other script in this repository, or other settings.

| Part | What it does | Time on your L40S |
|---|---|---|
| timing | Measures how long the reward model takes next to the image model. **Needs an otherwise idle GPU** | a few minutes |
| 1 | Our improved reward (`dense_fit`): 3 trainings at once, then their evaluations | ~1 h 15 min |
| 2 | `terminal`, `dense` and `coca` again with 2 more seeds: 6 trainings, then their evaluations | ~2 h 30 min |
| 3 | A control (`blurry_fit`): 3 trainings at once, then their evaluations | ~1 h 35 min |

Total: **about 5.5 hours**, based on the times of your last run. The parts are in order of priority: if time runs short,
part 1 matters most.

| Resource | Needed |
|---|---|
| GPU memory | ~25 GB (3 jobs at once). The script picks the number of jobs from the free memory. |
| Disk | ~1 GB more than last time |
| RAM | ~32 GB, as last time |

## Rules

1. Run everything from the repository root.
2. Do not change the code or the settings. The only allowed changes are the ones under "Problems".
3. Do not commit or push. Shayan does all git operations.
4. If a check fails, stop and report it. Do not work around it.

---

## 0. Setup

Use the same folder and `.venv` as last time. **Keep `results_ctm/frontier/` and `results_ctm/baselines_extra/`:** the new
tables and plots combine the old and the new runs.

```bash
cd rl-ctm-step-controller
git pull
ls experiments/run_final.sh experiments/time_costs.py      # both must exist
ls results_ctm/frontier/base.json                          # from the last run
```

If `base.json` is missing, the script makes it again, but tell Shayan that the old results are gone.

Over SSH, work inside `tmux` (or `screen`), so a lost connection does not stop the run.

## 1. Run

```bash
bash experiments/run_final.sh all
```

If it is interrupted, run the same command again: finished work is skipped, and interrupted trainings continue from their
last checkpoint.

If the GPU is only available for a short time, run the parts separately, in this order:

```bash
bash experiments/run_final.sh timing
bash experiments/run_final.sh 1
bash experiments/run_final.sh 2
bash experiments/run_final.sh 3
```

**After part 1, please already send Shayan `results_ctm/frontier/frontier.md`,** and let the script continue.

To follow the progress, in a second terminal: `tail -f results_ctm/frontier/logs/*.log`

## 2. Check

All results are in `results_ctm/frontier/`.

- [ ] The last line of the script is `ALL GOOD`, and there was no `FAILED` line.
- [ ] `timing.md` has 8 rows.
- [ ] These 12 folders have `final.json` and `snaps/eval.json`: `dense_fit_s0`, `_s1`, `_s2`; `blurry_fit_s0`, `_s1`, `_s2`;
      `terminal_s1`, `_s2`; `dense_s1`, `_s2`; `coca_s1`, `_s2`.
- [ ] In `frontier.md`, the rows `dense_fit`, `blurry_fit`, `terminal`, `dense` and `coca` say 3 seeds.

There are no right or wrong numbers. If the improved reward is not better, that is a valid result: report it as it is.

---

# 🛑 STOP HERE

**Do not run anything else.** No other settings, no more seeds.

---

## 3. Report

```bash
tar czf final.tar.gz --exclude='checkpoint.*' --exclude='e[0-9]*.pt' results_ctm/frontier
```

Send `final.tar.gz` (about 120 MB) to Shayan with this message filled in:

```text
Final run report
GPU:                      (name, memory)
Timing:                   finished yes / no     was the GPU idle: yes / no
Part 1:                   finished yes / no     run time:
Part 2:                   finished yes / no     run time:
Part 3:                   finished yes / no     run time:
Runs with FAILED (name), if any:
Anything unusual (errors, restarts, changes from "Problems"):
```

Also paste `frontier.md` and `timing.md`.

## Problems

| Problem | What to do |
|---|---|
| `no CUDA GPU found` | Torch does not see the GPU. Check that the `.venv` is the one from last time. |
| Another job used the GPU during the timing | Run `bash experiments/run_final.sh timing` again when the GPU is idle. |
| Out of memory | Close other GPU jobs, then run the same command again. Still failing: put `SLOTS=1` in front of the command (one job at a time, much slower), and say so in the report. |
| Short on time | Stop after any part: each one ends with a table of everything finished so far. Send what you have. |
| `weights are not finite` or `made no update` | Do not retry that run. Let the others finish, and report it with its log. |
| Any other `FAILED` | Run the same command once more (finished work is skipped). If it fails again, report the log from `results_ctm/frontier/logs/`. |
| Another GPU should be used | Put `GPU=1` (its number) in front of the command. |
