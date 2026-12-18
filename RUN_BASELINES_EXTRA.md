# Extra baselines on one large GPU (RTX PRO 6000), then stop

For you running the extra baselines. This file is all you need. Thank you for the GPU time!

**Your job:** set up once, run one script, check its output, send the results to Shayan, and wait.
**Not your job:** any other script in this repository, or other settings.

The script has three parts, in order of priority. If time runs short, part 1 matters most and part 3 least.

| Part | What it does | Training | Time on RTX PRO 6000 (estimate) |
|---|---|---|---|
| 1. `references` | Best-of-N sampling and a "ceiling" model: how far you get **without** training | none | ~20–30 min |
| 2. `coca` | A recent method (CoCA, 2025) that gives each step its own share of the final reward: 3 runs | yes | ~45 min |
| 3. `refl` | Fine-tuning with the reward's gradient instead of RL (ReFL/DRaFT): 6 runs | yes | ~1.5 h |

Total: **about 3 hours** plus ~20 min of setup. These are estimates from a slower GPU, so the real time may differ.
**GPU memory:** up to ~60 GB (part 3 runs 2 trainings at once, ~27 GB each; part 2 runs 3 smaller ones). If less than
64 GB of GPU memory is free, see "Out of memory" under "Problems". **Disk:** ~15 GB free.

## Rules

1. Run everything from the repository root.
2. Do not change the code or the settings. The only allowed changes are the ones under "Problems".
3. Do not commit or push. Shayan does all git operations.
4. If a check fails, stop and report it. Do not work around it.

---

## 0. Setup (once)

You need Linux, an NVIDIA GPU, Python 3.12, internet access and ~15 GB of free disk.

```bash
git clone git@github.com:shayanshabani/rl-ctm-step-controller.git     # access: ask Shayan
cd rl-ctm-step-controller
python3.12 -m venv .venv
```

Install `torch==2.15.0` and `torchvision==0.29.2` into `.venv` with the command for your CUDA version from
https://pytorch.org. The RTX PRO 6000 (Blackwell) needs a CUDA 12.8 or newer build. Then:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last command must print `True` and the GPU's name. If it prints `False`, fix the torch installation first.

Over SSH, work inside `tmux` (or `screen`), so a lost connection does not stop the run.

## 1. Run

```bash
bash experiments/run_baselines_extra.sh all
```

It downloads the models (~0.5 GB) and CIFAR-10, then runs parts 1, 2 and 3 one after the other. If it is interrupted,
run the same command again: finished work is skipped and interrupted runs continue from their last checkpoint.

If the GPU is only available for a short time, run the parts separately, in this order:

```bash
bash experiments/run_baselines_extra.sh references
bash experiments/run_baselines_extra.sh coca
bash experiments/run_baselines_extra.sh refl
```

To follow the progress, in a second terminal: `tail -f results_ctm/baselines_extra/logs/*.log`

## 2. Check

All results are in `results_ctm/baselines_extra/`.

- [ ] The script printed no `FAILED` line.
- [ ] **Part 1:** `references/references.md` has a table with 11 rows.
- [ ] **Part 2:** `coca/summary.md` has 1 row (`coca`) with 3 seeds, and `coca/curves.png` exists.
- [ ] **Part 3:** `refl/summary.md` has 2 rows (`refl_lr1e-4`, `refl_lr3e-5`) with 3 seeds each, and `refl/curves.png`
      exists.

There are no right or wrong numbers. A method that does not learn, or gets worse, is a valid result: report it as it is.

---

# 🛑 STOP HERE

**Do not run anything else**, and do not try other settings or more seeds. Shayan decides what comes next.

---

## 3. Report

```bash
tar czf baselines_extra.tar.gz --exclude='checkpoint.*' results_ctm/baselines_extra
```

Send `baselines_extra.tar.gz` (about 50 MB) to Shayan with this message filled in, then **wait for a reply**:

```text
Extra baselines report
GPU:                      (name, memory)
Part 1 references:        finished yes / no     run time:
Part 2 coca:              finished yes / no     run time:
Part 3 refl:              finished yes / no     run time:
Runs with FAILED (name), if any:
Anything unusual (errors, restarts, changes from "Problems"):
```

Also paste the three tables (`references.md`, `coca/summary.md`, `refl/summary.md`), and say if any `samples*.png`
look strange: noise, repeated images, or images that look nothing like airplanes, cars, birds, cats or frogs.

## Problems

| Problem | What to do |
|---|---|
| `no CUDA GPU found` | Torch does not see the GPU. Reinstall it with a CUDA 12.8+ build (see Setup). |
| `wrong checksum` | Google Drive refused the download. Open the link from the error message in a browser, save the file under the path it gives, and run the script again. |
| Out of memory, or less than 64 GB free | Close other GPU jobs. Then put `SLOTS=1 REFL_SLOTS=1` in front of the command (one training at a time: ~30 GB, but part 3 takes about twice as long), run it again, and say so in the report. |
| `weights are not finite` | Do not retry that run. Let the others finish, and report it with its log. |
| Any other `FAILED` | Run the same command once more (finished work is skipped). If it fails again, report the log from `results_ctm/baselines_extra/logs/`. |
| Another GPU should be used | Put `GPU=1` (its number) in front of the command. |
