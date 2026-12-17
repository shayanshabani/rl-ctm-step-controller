# Run the step 3 pilot, then stop

For the person (or AI agent) running the GPU experiments. Steps 1 and 2 are done; thank you. This file is all you need now.

**Your job:** run two short pilots (about 1.5 hours together on 2 × RTX 2080 Ti, estimate), send the results to Shayan, and wait.
**Not your job:** the `main` run, or choosing settings.

## Rules

1. Run everything from the repository root, on the same machine as steps 1 and 2. Keep its `.venv`, `pretrained/` and `data/`.
2. Do not change the code or the settings.
3. Do not commit or push. Shayan does all git operations.
4. If something fails, follow "Problems". Do not work around it.

## 1. Run

```bash
git pull
LR=1e-4 bash experiments/run_ctm_step3.sh pilot
LR=3e-4 bash experiments/run_ctm_step3.sh pilot
```

Each pilot fine-tunes the unconditional CTM four times for 40 epochs (and evaluates the original model once), on all GPUs.
If it is interrupted, run the same command again: finished runs are skipped and interrupted ones continue.

To follow the progress: `tail -f results_ctm/lora/pilot_*/logs/*.log`

## 2. Check

- [ ] Neither script printed `FAILED`.
- [ ] Both folders `results_ctm/lora/pilot_uncond_g0.5_lr1e-4_p0.01` and `..._lr3e-4_p0.01` contain `summary.md` with 5 rows,
      and `curves.png`.

There are no right or wrong numbers. A run that does not learn, or gets worse, is useful information: report it as it is.

---

# 🛑 STOP HERE

**Do not run `main`, and do not try other settings.** The pilots decide the learning rate and the strength of the proximity
term. Shayan makes that decision.

---

## 3. Report

```bash
tar czf step3_pilot.tar.gz results_ctm/lora
```

Send `step3_pilot.tar.gz` to Shayan with this message filled in, then **wait for a reply**:

```text
Step 3 pilot report
LR=1e-4 finished:   yes / no     run time:
LR=3e-4 finished:   yes / no     run time:
Anything unusual (errors, restarts):
```

Also paste both `summary.md` files.

## Problems

| Problem | What to do |
|---|---|
| `git pull` complains about local files | Stop and ask Shayan. Do not delete or overwrite results. |
| Out of memory | Close other GPU jobs and run the same command again. Still failing: put `EXTRA="--micro 10"` in front of the command and tell Shayan. |
| `made no update` or `weights are not finite` | Do not retry. Let the other runs finish, and report it with the log. |
| Any other `FAILED` | Run the same command once more. If it fails again, report the log from the `logs/` folder. |
