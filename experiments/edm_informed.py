"""Is the learned per-image schedule informed, or just the policy's sampling noise?

On the same starting noise (B per class) for each learned run:
  * stochastic:  the policy as in the final evaluation
  * greedy:      the most likely step at every state
  * shuffled:    the stochastic run's own schedules, handed to other images of the same class (and, separately, of
                 any class). Same NFE distribution; only the match between image and schedule is lost
  * fixed:       the best fixed schedule at the nearest NFE (paired test for the RQ3 gain)
Paired differences with bootstrap 95% intervals; exact sign test on fixes vs breaks. Also wall-clock per image.

  CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/edm_informed.py
  RLCTM_LEVELS=37 CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/edm_informed.py     # 37-level runs
Writes results_edm/informed.json (informed_fine.json for 37 levels)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import DEVICE, DT_CHOICES, NUM_TASKS, SELECTED_INDICES, T_STEPS, EvalClassifier, NavigatorPolicy
from edm_backend import BOTT_CH, TIME_DIM, EDMSampler, edm_sigmas, load_edm
from train_rl import DT_T, policy_act

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_edm"
SEL = torch.tensor(SELECTED_INDICES, device=DEVICE)
FINE = T_STEPS == 37
RUN_DIR = RES / ("runs_fine" if FINE else "runs")
RUNS = ([f"EF_T_eta{e}_s{s}" for e in ["1e-2", "3e-2"] for s in range(2)] if FINE else
        [f"EA_{r}_eta{e}_s{s}" for r in ["T", "D"] for e in ["3e-2", "1e-1"] for s in range(3)])
B = 500  # per class


def best_fixed():
    """{NFE: schedule} of the best fixed schedule (held-out accuracy) on this grid."""
    if FINE:
        fb = json.load(open(RES / "fine_baselines.json"))["final"].values()
    else:
        fb = json.load(open(RES / "schedules_full_cond.json"))
    out = {}
    for r in fb:
        if r["nfe"] not in out or r["acc_eval"] > out[r["nfe"]]["acc_eval"]:
            out[r["nfe"]] = r
    return {n: tuple(r["schedule"]) for n, r in out.items()}


def load_policy(run):
    pol = NavigatorPolicy(bottleneck_ch=BOTT_CH, time_dim=TIME_DIM, dt_classes=len(DT_CHOICES),
                          num_tasks=NUM_TASKS).to(DEVICE).eval()
    pol.load_state_dict(torch.load(RUN_DIR / run / "policy.pt", map_location=DEVICE)["policy"])
    return pol


@torch.no_grad()
def run_policy(sampler, pol, x, idx, task, greedy):
    n = x.shape[0]
    seqs = [[] for _ in range(n)]
    for _ in range(T_STEPS):
        active = idx > 0
        if not active.any():
            break
        x0, _, bott, te = sampler.features(x, idx)
        _, dti, _ = policy_act(pol, bott, te, task, control_dt=1, control_omega=0, greedy=greedy)
        xn, idn = sampler.step(x, idx, x0, None, torch.zeros(n, device=DEVICE), DT_T[dti])
        for i in torch.nonzero(active)[:, 0].tolist():
            seqs[i].append(int(idx[i] - idn[i]))
        x = torch.where(active.view(-1, 1, 1, 1), xn, x)
        idx = torch.where(active, idn, idx)
    return x, [tuple(s) for s in seqs]


@torch.no_grad()
def run_schedules(sampler, x, idx, seqs):
    """Each image i through its own fixed schedule seqs[i] (grouped by schedule)."""
    out = torch.empty_like(x)
    labels = sampler.labels
    groups = {}
    for i, s in enumerate(seqs):
        groups.setdefault(s, []).append(i)
    for s, ii in groups.items():
        ii = torch.tensor(ii, device=DEVICE)
        xi, di = x[ii], idx[ii]
        sampler.labels = labels[ii]
        for dt in s:
            x0, _, _, _ = sampler.features(xi, di)
            xi, di = sampler.step(xi, di, x0, None, torch.zeros(len(ii), device=DEVICE), torch.full_like(di, dt))
        out[ii] = xi
    sampler.labels = labels
    return out


def paired(a, b, rng, n_boot=10000):
    """Mean of a - b (percentage points) with a bootstrap 95% interval, and the exact two-sided sign test."""
    d = a.astype(float) - b.astype(float)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    fixes, breaks = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n, k = fixes + breaks, min(fixes, breaks)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return {"diff_pts": 100 * d.mean(), "ci95_pts": [100 * float(np.percentile(boots, 2.5)),
                                                       100 * float(np.percentile(boots, 97.5))],
            "fixes": fixes, "breaks": breaks, "p_sign": p}


def main():
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    E = EvalClassifier()
    fixed = best_fixed()
    rng = np.random.default_rng(0)
    path = RES / ("informed_fine.json" if FINE else "informed.json")
    res = json.load(open(path)) if path.exists() else {}
    for run in RUNS:
        if run in res or not (RUN_DIR / run / "policy.pt").exists():
            continue
        pol = load_policy(run)
        torch.manual_seed(1)
        hits = {k: [] for k in ["stoch", "greedy", "shuf_class", "shuf_all", "fixed"]}
        nfe = {k: [] for k in ["stoch", "greedy"]}
        noise, seqs_all, tasks = [], [], []
        for c in range(NUM_TASKS):
            task = torch.full((B,), c, device=DEVICE, dtype=torch.long)
            sampler.set_labels(SEL[task])
            x_T, idx_T = sampler.init_noise(B, torch.Generator(device=DEVICE).manual_seed(8000 + c))
            sampler.gen = None
            ok = lambda x: (E.probs(x).argmax(-1) == SEL[c]).cpu().numpy().astype(int)
            xs, seqs = run_policy(sampler, pol, x_T, idx_T, task, greedy=False)
            hits["stoch"].append(ok(xs))
            nfe["stoch"] += [len(s) for s in seqs]
            xg, sg = run_policy(sampler, pol, x_T, idx_T, task, greedy=True)
            hits["greedy"].append(ok(xg))
            nfe["greedy"] += [len(s) for s in sg]
            perm = rng.permutation(B)
            hits["shuf_class"].append(ok(run_schedules(sampler, x_T, idx_T, [seqs[j] for j in perm])))
            noise.append((x_T, idx_T))
            seqs_all += seqs
            tasks.append(task)
        # shuffle across all classes: each class batch gets a random draw of everyone's schedules
        perm = rng.permutation(len(seqs_all))
        for c, (x_T, idx_T) in enumerate(noise):
            sampler.set_labels(SEL[tasks[c]])
            got = [seqs_all[j] for j in perm[c * B:(c + 1) * B]]
            hits["shuf_all"].append((E.probs(run_schedules(sampler, x_T, idx_T, got)).argmax(-1) == SEL[c])
                                    .cpu().numpy().astype(int))
        n_fix = min(fixed, key=lambda n: abs(n - np.mean(nfe["stoch"])))
        for c, (x_T, idx_T) in enumerate(noise):
            sampler.set_labels(SEL[tasks[c]])
            xf = run_schedules(sampler, x_T, idx_T, [fixed[n_fix]] * B)
            hits["fixed"].append((E.probs(xf).argmax(-1) == SEL[c]).cpu().numpy().astype(int))
        h = {k: np.concatenate(v) for k, v in hits.items()}
        r = {"acc": {k: float(v.mean()) for k, v in h.items()},
             "nfe": {k: float(np.mean(v)) for k, v in nfe.items()},
             "fixed_schedule": list(fixed[n_fix]),
             "distinct_schedules": len(set(seqs_all)),
             "stoch_vs_shuf_class": paired(h["stoch"], h["shuf_class"], rng),
             "stoch_vs_shuf_all": paired(h["stoch"], h["shuf_all"], rng),
             "greedy_vs_stoch": paired(h["greedy"], h["stoch"], rng),
             "stoch_vs_fixed": paired(h["stoch"], h["fixed"], rng)}
        res[run] = r
        print(run, json.dumps(r), flush=True)
        json.dump(res, open(path, "w"), indent=2)

    # wall-clock: one network call alone vs with the controller (policy forward + bookkeeping), batch 500
    if "timing" not in res:
        pol = load_policy(RUNS[0])
        task = torch.zeros(B, device=DEVICE, dtype=torch.long)
        sampler.set_labels(SEL[task])
        x, idx = sampler.init_noise(B, torch.Generator(device=DEVICE).manual_seed(0))
        sampler.gen = None
        t = {}
        with torch.no_grad():
            for name, use_pol in [("call", False), ("call_and_policy", True)] * 2:  # first pass warms up
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(10):
                    x0, _, bott, te = sampler.features(x, idx)
                    if use_pol:
                        policy_act(pol, bott, te, task, control_dt=1, control_omega=0)
                torch.cuda.synchronize()
                t[name] = (time.time() - t0) / 10 / B * 1e3  # ms per image per call
        res["timing"] = {"ms_per_image_call": t["call"], "ms_per_image_call_with_policy": t["call_and_policy"],
                         "overhead_pct": 100 * (t["call_and_policy"] / t["call"] - 1), "batch": B,
                         "gpu": torch.cuda.get_device_name()}
        print("timing", res["timing"], flush=True)
        json.dump(res, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
