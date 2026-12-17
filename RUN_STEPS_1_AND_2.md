# Run steps 1 and 2, then stop

For running the GPU experiments. This file is all you need.

**Your job:** run two scripts, check their output, send the results to Shayan, and wait.
**Not your job:** fine-tuning, or any other step in `docs/05_final_plan_and_runbook.md`.

| | What it does | Time on 2 × RTX 2080 Ti (estimate) |
|---|---|---|
| Step 1 | Tests the pretrained CTM image generator and checks it against its authors' numbers | ~40 min (~1.5 h on one GPU) |
| Step 2 | Measures how early CTM's intermediate images predict the final one | ~20 min (uses one GPU) |

## Rules

1. Run everything from the repository root.
4. If a check fails, stop and report it. Do not work around it.

---

## 0. Setup (once)

You need Linux, an NVIDIA GPU with about 11 GB of memory, Python 3.12, internet access and about 10 GB of free disk space.

```bash
git clone git@github.com:shayanshabani/rl-ctm-step-controller.git   # already cloned? run: git pull
cd rl-ctm-step-controller
python3.12 -m venv .venv                                            # skip if .venv already exists
```

Install `torch==2.15.0` and `torchvision==0.29.2` into `.venv` with the command for your CUDA version from
https://pytorch.org, then:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

The last command must print `True` and the number of GPUs. If it prints `False`, fix the torch installation first.

Over SSH, work inside `tmux`, so a lost connection does not stop the run.

## 1. Step 1

```bash
bash experiments/run_ctm_step1.sh
```

It downloads the models and CIFAR-10, runs a 1–2 minute check, then does the full evaluation. If it is interrupted, run the
same command again: finished parts are skipped.

To follow the progress, in a second terminal: `tail -f results_ctm/logs/baselines_cond.log`

**Check before you continue.** All three must be true:
- [ ] The output contains `CHECK PASSED`.
- [ ] The script ended without a `FAILED` line.
- [ ] The last line of `results_ctm/baselines.md` says `All 5 rows with an authors' value are within 0.15 FID of it.`

For reference, these are the authors' FID values: conditional 1.73 (1 call) and 1.62 (2 calls); unconditional 1.94, 1.88 and
1.86 (1, 2 and 4 calls). The rows for 8 calls, and for conditional at 4 calls, have no reference value. That is normal.

**If any of the three is not true, do not run step 2.** Go to "Report" and send what you have.

## 2. Step 2

```bash
bash experiments/run_ctm_step2.sh
```

It can also be interrupted and started again with the same command.

**Check:**
- [ ] `results_ctm/reliability.md` exists and has 8 tables (4 conditional, 4 unconditional), each with 2000 paths.
- [ ] `results_ctm/fig_reliability_ctm.png` exists.

There are no right or wrong numbers in step 2. Report them as they are, even if they look surprising.

---

# 🛑 STOP HERE

**Do not start anything else.** Do not write or run fine-tuning code, train a controller, or try other settings.
The results of steps 1 and 2 decide which model we fine-tune and with which settings. Shayan makes that decision.

---

## 3. Report

Pack the results:

```bash
tar czf results_ctm.tar.gz results_ctm
```

Send `results_ctm.tar.gz` to Shayan with this message filled in:

```text
Steps 1 and 2 report
GPU(s):
Step 1 finished:            yes / no
  CHECK PASSED:             yes / no
  last line of baselines.md:
  run time:
Step 2 finished:            yes / no / not started
  run time:
Anything unusual (errors, restarts, smaller batch size):
```

Also paste the contents of `results_ctm/baselines.md` and `results_ctm/reliability.md`. Then **wait for Shayan's reply**.
Keep the machine's `.venv`, `pretrained/` and `data/` folders, because the next step needs them.

## Problems

| Problem | What to do |
|---|---|
| `no CUDA GPU found` | Torch does not see the GPU. Reinstall it for your CUDA version (see Setup). |
| `wrong checksum` | Google Drive refused the download. Open the link from the error message in a browser, save the file under the path it gives, and run the script again. |
| Out of memory in step 1 | Close other GPU jobs and run the script again. Still failing: run the three commands below, then do the step 1 checks. |
| Out of memory in step 2 | Close other GPU jobs and run the script again. Still failing: run the two commands below, then do the step 2 checks. |
| `CHECK FAILED`, or the FID does not match | Stop and report. Include the `results_ctm/check_*.png` images. |
| Any other error | Run the same script once more. If it fails again, stop and report the full error text. |

Step 1 with less memory:

```bash
.venv/bin/python experiments/ctm_baselines.py run --kind cond --batch 100
.venv/bin/python experiments/ctm_baselines.py run --kind uncond --batch 100
.venv/bin/python experiments/ctm_baselines.py table
```

Step 2 with less memory:

```bash
.venv/bin/python experiments/ctm_reliability.py run --batch 100
.venv/bin/python experiments/ctm_reliability.py report
```
