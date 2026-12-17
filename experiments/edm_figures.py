"""Post-processing for the EDM runs: summary table, dense-vs-terminal stats, learned schedules, sample figure.

  .venv/bin/python experiments/edm_figures.py
Writes results_edm/summary.{csv,md}, variance.json, learned_schedules.json, fig_samples_edm.png
"""
import glob
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision

from make_figures import CLASSES, load

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_edm"
KEYS = ["p_reward", "acc_eval", "nfe", "fid_sel5", "precision_sel5", "recall_sel5", "fid_all10"]


def summary():
    rows = []
    for d in sorted(glob.glob(str(RES / "runs" / "*_s*"))):
        d = Path(d)
        f = load(d / "final_eval.json")
        if not f:
            continue
        name, seed = d.name.rsplit("_s", 1)
        rows.append({"config": name, "seed": int(seed), **f, **(load(d / "fid.json") or {})})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "summary.csv", index=False)
    keys = [k for k in KEYS if k in df]
    agg = df.groupby("config")[keys].agg(["mean", "std", "count"])
    with open(RES / "summary.md", "w") as fh:
        fh.write("| config | n | " + " | ".join(keys) + " |\n|---|---|" + "---|" * len(keys) + "\n")
        for c in agg.index:
            n = int(agg.loc[c, (keys[0], "count")])
            cells = []
            for k in keys:
                m, s = agg.loc[c, (k, "mean")], agg.loc[c, (k, "std")]
                cells.append(f"{m:.3f}" + (f" ± {s:.3f}" if n > 1 and not np.isnan(s) else ""))
            fh.write(f"| {c} | {n} | " + " | ".join(cells) + " |\n")
    print(open(RES / "summary.md").read())


def variance():
    """Raw advantage std over the first 30 epochs, and epochs until train P(target) reaches 95% of its final level."""
    out = {}
    for base in ["EA_{}_eta1.5e-1", "EA_{}_eta1e-1", "EA_{}_eta3e-2", "EA_{}_eta1e-2", "EAG_{}_eta3e-2", "EG_{}",
                 "UAG_{}_eta1e-2"]:
        for rew in ["T", "D"]:
            name = base.format(rew)
            vals, conv = [], []
            for p in glob.glob(str(RES / "runs" / f"{name}_s*" / "train_log.csv")):
                df = pd.read_csv(p)
                vals.append(df["adv_std_raw"].iloc[:30].mean())
                sm = df["train_p_final"].rolling(10, min_periods=1).mean()
                target = 0.95 * sm.iloc[-30:].mean()
                conv.append(int(df["epoch"][np.argmax(sm.values >= target)]))
            if vals:
                out[name] = {"adv_std_first30": float(np.mean(vals)), "n": len(vals),
                             "epochs_to_95pct": float(np.mean(conv))}
    json.dump(out, open(RES / "variance.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


@torch.no_grad()
def learned_schedules(runs=("EA_T_eta1.5e-1_s0", "EA_T_eta1e-1_s0", "EA_D_eta1e-1_s0", "EA_T_eta3e-2_s0",
                            "EA_D_eta3e-2_s0")):
    from common import DEVICE, DT_CHOICES, NUM_TASKS, NavigatorPolicy, SELECTED_INDICES
    from edm_backend import BOTT_CH, TIME_DIM, EDMSampler, edm_sigmas, load_edm
    from train_rl import DT_T, policy_act
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    sel = torch.tensor(SELECTED_INDICES, device=DEVICE)
    out = {}
    for run in runs:
        p = RES / "runs" / run / "policy.pt"
        if not p.exists():
            continue
        pol = NavigatorPolicy(bottleneck_ch=BOTT_CH, time_dim=TIME_DIM, dt_classes=len(DT_CHOICES),
                              num_tasks=NUM_TASKS).to(DEVICE).eval()
        pol.load_state_dict(torch.load(p, map_location=DEVICE)["policy"])
        cnt = {c: Counter() for c in range(NUM_TASKS)}
        g = torch.Generator(device=DEVICE).manual_seed(999)
        for c in range(NUM_TASKS):
            B = 500
            task = torch.full((B,), c, device=DEVICE, dtype=torch.long)
            sampler.set_labels(sel[task])
            x, idx = sampler.init_noise(B, g)
            seqs = [[] for _ in range(B)]
            for _ in range(10):
                x0, _, bott, te = sampler.features(x, idx)
                om, dti, _ = policy_act(pol, bott, te, task, control_dt=1, control_omega=0)
                active = idx > 0
                for i in torch.nonzero(active)[:, 0].tolist():
                    seqs[i].append(int(DT_T[dti[i]]))
                xn, idn = sampler.step(x, idx, x0, None, om, DT_T[dti])
                x = torch.where(active.view(-1, 1, 1, 1), xn, x)
                idx = torch.where(active, idn, idx)
                if not active.any():
                    break
            cnt[c].update(tuple(s) for s in seqs)
        total = sum(cnt.values(), Counter())
        out[run] = {"top5": [[list(k), v / 2500] for k, v in total.most_common(5)],
                    "per_class_top": {CLASSES[c]: [list(cnt[c].most_common(1)[0][0]), cnt[c].most_common(1)[0][1] / 500]
                                      for c in range(NUM_TASKS)},
                    "distinct": len(total)}
        print(run, json.dumps(out[run]), flush=True)
    json.dump(out, open(RES / "learned_schedules.json", "w"), indent=2)


def samples_figure():
    panels = [("ET_s0", "Fixed 3-step schedule\nΔt = 4, 4, 2 (no RL)"),
              ("EA_D_eta1e-1_s0", "RL: learned Δt, dense\nη = 0.1"),
              ("EA_D_eta3e-2_s0", "RL: learned Δt, dense\nη = 0.03"),
              ("UAG_D_eta1e-2_s0", "Unconditional EDM, RL Δt + γ\ndense, η = 0.01")]
    panels = [(r, t) for r, t in panels if (RES / "runs" / r / "final_samples.pt").exists()]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.9))
    for ax, (r, t) in zip(np.atleast_1d(axes), panels):
        d = torch.load(RES / "runs" / r / "final_samples.pt")
        x, task = d["images"], d["task"]
        idx = torch.cat([torch.nonzero(task == c)[:6, 0] for c in range(5)])
        g = torchvision.utils.make_grid((x[idx].clamp(-1, 1) + 1) / 2, nrow=6, padding=2, pad_value=1)
        ax.imshow(g.permute(1, 2, 0).numpy(), interpolation="nearest")
        f, fid = load(RES / "runs" / r / "final_eval.json"), load(RES / "runs" / r / "fid.json")
        sub = f"NFE {f['nfe']:.1f} · reward P {f['p_reward']:.2f} · held-out {100 * f['acc_eval']:.0f}%"
        if fid:
            sub += f"\nFID {fid['fid_sel5']:.0f} · precision {fid['precision_sel5']:.2f}"
        ax.set_title(t, fontsize=13)
        ax.set_xlabel(sub, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([(i + 0.5) * 34 for i in range(5)])
        ax.set_yticklabels(CLASSES if ax is np.atleast_1d(axes)[0] else [""] * 5, fontsize=12)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    plt.tight_layout()
    plt.savefig(RES / "fig_samples_edm.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    import sys
    steps = sys.argv[1:] or ["summary", "variance", "samples"]
    if "summary" in steps:
        summary()
    if "variance" in steps:
        variance()
    if "samples" in steps:
        samples_figure()
    if "schedules" in steps:
        learned_schedules()
