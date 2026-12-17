"""Post-processing for the midterm: summary table, sample-comparison figure, dense-vs-terminal stats.

  .venv/bin/python experiments/make_figures.py
Writes results/summary.csv, results/summary.md, results/fig_samples_compare.png, results/variance.json
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CLASSES = ["airplane", "automobile", "bird", "cat", "frog"]


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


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
    keys = ["p_reward", "acc_eval", "nfe", "fid_all10", "precision_all10", "recall_all10", "fid_sel5"]
    keys = [k for k in keys if k in df]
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
    return df


def variance():
    """Raw (pre-normalisation) advantage std and return std: dense vs terminal, same action space."""
    out = {}
    for base in ["S", "A", "AS"]:
        for rew in ["T", "D"]:
            vals, conv = [], []
            for p in glob.glob(str(RES / "runs" / f"{base}_{rew}_s*" / "train_log.csv")):
                df = pd.read_csv(p)
                if df["epoch"].max() < 300:
                    continue
                vals.append(df["adv_std_raw"].iloc[:50].mean())
                # epochs until train P(target) first reaches 95% of its final 50-epoch mean
                sm = df["train_p_final"].rolling(10, min_periods=1).mean()
                target = 0.95 * sm.iloc[-50:].mean()
                conv.append(int(df["epoch"][np.argmax(sm.values >= target)]))
            if vals:
                out[f"{base}_{rew}"] = {"adv_std_first50": float(np.mean(vals)), "n": len(vals),
                                        "epochs_to_95pct": float(np.mean(conv))}
    json.dump(out, open(RES / "variance.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


def samples_figure():
    panels = [("T_s0", "Teacher (no RL)\nfixed Δt = 4, 4, 2"),
              ("AS_D_s0", "RL: Δt + steer, dense\nstep cost η = 0.01"),
              ("A_D_eta0_s0", "RL: Δt only, dense\nno step cost"),
              ("AS_D_eta0_s0", "RL: Δt + steer, dense\nno step cost")]
    panels = [(r, t) for r, t in panels if (RES / "runs" / r / "final_samples.pt").exists()]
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
            sub += f"\nFID {fid['fid_all10']:.0f} · precision {fid['precision_all10']:.2f}"
        ax.set_title(t, fontsize=13)
        ax.set_xlabel(sub, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([(i + 0.5) * 34 for i in range(5)])
        ax.set_yticklabels(CLASSES if ax is np.atleast_1d(axes)[0] else [""] * 5, fontsize=12)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    plt.tight_layout()
    plt.savefig(RES / "fig_samples_compare.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    summary()
    variance()
    samples_figure()
