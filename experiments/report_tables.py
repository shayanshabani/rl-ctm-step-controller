"""Tables and figures for the final report from the step 3 results (CPU only, a few seconds).

  python experiments/report_tables.py                 # default folders below; writes report_figures/

Inputs (folders as returned by the servers, unpacked):
  --main   step 3 main run          (train_lora.py runs: terminal, dense, dense_prox, terminal_prox, dense_blurry, base)
  --extra  extra baselines          (coca/, refl/, references/references.json)
Outputs in --out:
  comparison.md       every method at the end of training and every reference point, one table
  speed.md            training network calls and epochs until the fixed-noise reward first reaches a level
  reward_vs_calls.png reward during training against training network calls (mean over seeds)
  reward_vs_calls_main.png  the same, main run only, mean ± std over seeds, one paper column wide
  samples_grid.png    4 rows of samples each: original CTM, terminal, dense, ReFL (lr 1e-4)
  reward_vs_fid.png   end of training: FID and recall against reward, with best-of-N and the conditional ceiling
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["airplane", "automobile", "bird", "cat", "frog"]
LEVELS = (0.6, 0.7, 0.75, 0.8, 0.85)
LABEL = {"base": "original CTM (4 jumps)", "terminal": "PPO, terminal reward", "terminal_prox": "PPO, terminal + prox",
         "dense": "PPO, dense reward (ours)", "dense_prox": "PPO, dense + prox (ours)",
         "dense_blurry": "PPO, dense with blurry estimate", "coca": "PPO, CoCA credit assignment",
         "refl_lr3e-5": "ReFL / DRaFT, lr 3e-5", "refl_lr1e-4": "ReFL / DRaFT, lr 1e-4"}


def balance(d):
    """Normalised entropy of the judge's class shares among the 5 targets: 1 = all equally often, 0 = one class."""
    p = [d[f"share_{c}"] for c in CLASSES]
    p = [x / sum(p) for x in p]
    return -sum(x * math.log(x) for x in p if x > 0) / math.log(5)


def runs(folder):
    """One row per finished run, with its training log."""
    out = []
    for f in sorted(Path(folder).glob("*/final.json")):
        cfg = json.load(open(f.parent / "config.json"))
        d = json.load(open(f))
        log = pd.read_csv(f.parent / "train_log.csv") if (f.parent / "train_log.csv").exists() else None
        d.update(run=cfg["name"], seed=cfg["seed"], balance=balance(d), log=log,
                 drift=log["kl_ref"].dropna().tail(5).mean() if log is not None and len(log) > 1 else float("nan"),
                 calls_per_image=cfg.get("jumps", 4), reward_calls_per_image=0)
        out.append(d)
    return out


def fmt(s, dec):
    s = s.dropna()
    if s.empty:
        return "-"
    return f"{s.mean():.{dec}f}" + (f" ± {s.std():.{dec}f}" if len(s) > 1 else "")


def main(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = Path(a.extra)
    rows = runs(a.main) + runs(extra / "coca") + runs(extra / "refl")
    df = pd.DataFrame(rows)
    order = [n for n in LABEL if n in set(df["run"])] + sorted(set(df["run"]) - set(LABEL))
    refs = json.load(open(extra / "references" / "references.json")) if (extra / "references" / "references.json").exists() else {}

    cols = [("p_reward", "Reward", 3), ("acc_eval", "Held-out ViT", 3), ("fid", "FID-5k", 1), ("precision", "Precision", 3),
            ("recall", "Recall", 3), ("balance", "Class balance", 2), ("drift", "Drift", 1)]
    lines = ["# Step 3: all methods", "",
             "Mean ± std over seeds; 5000 images each, against the 5 target classes. Reward = P(any of the 5 classes) "
             "under the ResNet-18 that trains; held-out ViT = share the ViT judge puts in the 5 classes. Class balance: "
             "normalised entropy of the judge's class shares among the 5 (1 = equal). Drift: KL of the tuned jumps to "
             "the original CTM, last 5 epochs. Calls: network calls per image when sampling; reward calls: classifier "
             "calls per image when sampling.", "",
             "| Method | Seeds | " + " | ".join(c[1] for c in cols) + " | Calls | Reward calls | Training calls (k) |",
             "|---" * (len(cols) + 5) + "|"]
    for name in order:
        g = df[df["run"] == name]
        cells = [fmt(g[c], d) for c, _, d in cols]
        tc = "0" if name == "base" else fmt(g["train_calls"] / 1e3, 0)
        lines.append(f"| {LABEL.get(name, name)} | {len(g)} | " + " | ".join(cells) + f" | 4 | 0 | {tc} |")
    for r in sorted(refs.values(), key=lambda r: (r["kind"], r["sampler"], r["N"])):
        name = (f"best of {r['N']} ({r['sampler']})" if r["kind"] == "best_of" else f"conditional CTM, ceiling ({r['sampler']})")
        r = {**r, "balance": balance(r), "drift": float("nan")}
        cells = [fmt(pd.Series([r[c]]), d) for c, _, d in cols]
        lines.append(f"| {name} | - | " + " | ".join(cells) + f" | {r['calls_per_image']} | {r['reward_calls_per_image']} | 0 |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), "\n")

    # speed: when does the fixed-noise reward (500 images, every 10 epochs) first reach each level?
    lines = ["# Training cost to reach a reward", "",
             "From the fixed-noise evaluation during training (500 images every 10 epochs), linear between "
             "evaluations. Thousands of training network calls (epochs in brackets), mean over the seeds that reach "
             "the level; (k/n) when only k of n seeds do; - when none does. CoCA and ReFL ran on another GPU, whose "
             "fixed noise gave 0.45 at epoch 0 instead of 0.49.", "",
             "| Method | " + " | ".join(f"reward {t}" for t in LEVELS) + " |", "|---" * (len(LEVELS) + 1) + "|"]
    for name in order:
        if name == "base":
            continue
        cells = []
        for t in LEVELS:
            hit = []
            for L in df[df["run"] == name]["log"]:
                e = L.dropna(subset=["eval_p_reward"]).reset_index(drop=True)
                for i in range(1, len(e)):
                    r0, r1 = e.loc[i - 1, "eval_p_reward"], e.loc[i, "eval_p_reward"]
                    if r0 < t <= r1:
                        w = (t - r0) / (r1 - r0)
                        hit.append([e.loc[i - 1, c] + w * (e.loc[i, c] - e.loc[i - 1, c]) for c in ("calls", "epoch")])
                        break
            n = (df["run"] == name).sum()
            if not hit:
                cells.append("-"); continue
            calls, ep = (sum(x) / len(x) for x in zip(*hit))
            cells.append(f"{calls / 1e3:.0f} ({ep:.0f})" + (f" ({len(hit)}/{n})" if len(hit) < n else ""))
        lines.append(f"| {LABEL.get(name, name)} | " + " | ".join(cells) + " |")
    (out / "speed.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, name in enumerate(n for n in order if n != "base"):
        L = pd.concat(list(df[df["run"] == name]["log"]))
        ev = L.dropna(subset=["eval_p_reward"]).groupby("epoch").mean(numeric_only=True)
        ax.plot(ev["calls"] / 1e3, ev["eval_p_reward"], "-", color=f"C{i}", label=LABEL.get(name, name))
    ax.set_xlabel("training network calls (thousands)"); ax.set_ylabel("reward (fixed noise, 500 images)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "reward_vs_calls.png", dpi=160)

    # the same from the main run only (one machine), mean ± std over seeds, in the size of one paper column
    main_runs = [n for n in order if n != "base" and n in set(r["run"] for r in runs(a.main))]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, name in enumerate(main_runs):
        L = pd.concat(list(df[df["run"] == name]["log"])).dropna(subset=["eval_p_reward"])
        g = L.groupby("epoch")
        m, s, c = g["eval_p_reward"].mean(), g["eval_p_reward"].std(), g["calls"].mean() / 1e3
        ax.plot(c, m, "-", color=f"C{i}", lw=1.2, label=LABEL.get(name, name).replace("PPO, ", ""))
        ax.fill_between(c, m - s, m + s, color=f"C{i}", alpha=0.15, lw=0)
    ax.set_xlabel("training network calls (thousands)", fontsize=8); ax.set_ylabel("reward", fontsize=8)
    ax.tick_params(labelsize=7); ax.grid(alpha=0.3); ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "reward_vs_calls_main.png", dpi=300)

    # sample grids: the first 4 rows of samples.png of seed 0 (10 per row, 32 px + 2 px padding)
    from PIL import Image
    picks = [("original CTM", Path(a.main) / "base_s0"), ("terminal", Path(a.main) / "terminal_s0"),
             ("dense", Path(a.main) / "dense_s0"), ("ReFL, lr 1e-4", extra / "refl" / "refl_lr1e-4_s0")]
    picks = [(t, d / "samples.png") for t, d in picks if (d / "samples.png").exists()]
    if picks:
        fig, axes = plt.subplots(1, len(picks), figsize=(7.2, 1.45))
        for ax, (t, f) in zip(axes, picks):
            im = Image.open(f)
            ax.imshow(im.crop((0, 0, im.width, 2 + 4 * 34))); ax.set_title(t, fontsize=8); ax.axis("off")
        fig.tight_layout(pad=0.3); fig.savefig(out / "samples_grid.png", dpi=300)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, name in enumerate(order):
        g = df[df["run"] == name]
        for ax, col in zip(axes, ["fid", "recall"]):
            ax.plot(g["p_reward"], g[col], "o", color="k" if name == "base" else f"C{i - 1}", ms=5,
                    label=LABEL.get(name, name) if ax is axes[0] else None)
    for sampler, style in [("1jump", "k--"), ("4jump", "k:")]:
        pts = sorted((r for r in refs.values() if r["kind"] == "best_of" and r["sampler"] == sampler), key=lambda r: r["N"])
        for ax, col in zip(axes, ["fid", "recall"]):
            ax.plot([r["p_reward"] for r in pts], [r[col] for r in pts], style, marker=".",
                    label=f"best of N, {sampler} (no training)" if ax is axes[0] else None)
    for r in refs.values():
        if r["kind"] == "ceiling" and r["sampler"] == "4jump":
            for ax, col in zip(axes, ["fid", "recall"]):
                ax.plot(r["p_reward"], r[col], "k*", ms=12, label="conditional CTM (ceiling)" if ax is axes[0] else None)
    axes[0].set_ylim(0, 80); axes[0].set_ylabel("FID-5k (lower is better)"); axes[1].set_ylabel("recall")
    axes[0].annotate("ReFL runs: FID 130-255, off the chart", (0.02, 0.95), xycoords="axes fraction", fontsize=7)
    for ax in axes:
        ax.set_xlabel("reward"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 0.92))
    fig.tight_layout(); fig.savefig(out / "reward_vs_fid.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=str(ROOT / "step-3-main-results/results_ctm/lora/main_uncond_g0.5_lr3e-4_p0.01"))
    ap.add_argument("--extra", default=str(ROOT / "step-baselines-extra-results/results_ctm/baselines_extra"))
    ap.add_argument("--out", default=str(ROOT / "report_figures"))
    main(ap.parse_args())
