# Run the step 3 main experiment, then stop

The pilot worked; thank you. This file is all you need now.

**Your job:** run one script (about 7 hours on 2 × RTX 2080 Ti, estimate), send the results to Shayan, and wait.

## Rules

1. Run everything from the repository root, on the same machine as before. Keep `.venv`, `pretrained/`, `data/` and the
   pilot results in `results_ctm/lora/pilot_*`.
2. Do not change the code or the settings. The defaults are the chosen ones: no `LR`, `KIND`, `GAMMA` or `PROX`.
3. Do not commit or push. Shayan does all git operations.
4. If something fails, follow "Problems". Do not work around it.

## 1. Run

```bash
git pull
bash experiments/run_ctm_step3.sh main
```

It trains 5 configurations with 3 seeds each (15 runs of 150 epochs) and evaluates the original model once, on all GPUs.
If it is interrupted (lost connection, reboot), run the same command again: finished runs are skipped and interrupted
ones continue from their last checkpoint. Run it in `tmux` or as a background job, so it survives a lost connection.

To follow the progress: `tail -f results_ctm/lora/main_*/logs/*.log`

## 2. Check

- [ ] The script did not print `FAILED`.
- [ ] `results_ctm/lora/main_uncond_g0.5_lr3e-4_p0.01/summary.md` has 6 rows (`base` and 5 configurations); every row
      except `base` says 3 seeds.
- [ ] `curves.png` exists in the same folder.

There are no right or wrong numbers. Report them as they are.

---

# 🛑 STOP HERE

**Do not start anything else.** Do not rerun with other settings and do not add seeds. Shayan decides the next step.

---

## 3. Report

```bash
tar czf step3_main.tar.gz --exclude='checkpoint.*' results_ctm/lora/main_uncond_g0.5_lr3e-4_p0.01
```

Send `step3_main.tar.gz` to Shayan with this message filled in, then **wait for a reply**:

```text
Step 3 main report
Finished:        yes / no      run time:
Runs with FAILED (name and seed), if any:
Anything unusual (errors, restarts):
```

Also paste `summary.md`, and look at a few `samples.png` files: say if any of them look strange (noise, repeated images,
mostly one class).

## Problems

| Problem | What to do |
|---|---|
| `git pull` complains about local files | Stop and ask Shayan. Do not delete or overwrite results. |
| Out of memory | Close other GPU jobs and run the same command again. Still failing: put `EXTRA="--micro 10"` in front of the command and tell Shayan. |
| `made no update` or `weights are not finite` | Do not retry that run. Let the others finish, and report it with its log. |
| Any other `FAILED` | Run the same command once more (finished runs are skipped). If it fails again, report the log from the `logs/` folder. |
| Not finished by 21 December, evening | Let it continue, but tell Shayan which runs are done. |
