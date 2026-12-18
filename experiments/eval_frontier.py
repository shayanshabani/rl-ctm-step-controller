"""Reward against image quality along training: the fair way to compare fine-tuning methods.

  python experiments/eval_frontier.py base  --out results_ctm/frontier           # the original CTM (epoch 0)
  python experiments/eval_frontier.py run   --dir results_ctm/frontier/dense_s0  # every snapshot of one run
  python experiments/eval_frontier.py table --out results_ctm/frontier [--refs .../references.json]

A run's final numbers only say where it stopped. A method that learns faster also drifts further in the same number of
epochs, so a higher reward with a worse FID can be the same trade-off, just further along. Here every adapter snapshot
(train_lora.py / train_refl.py with --snap_every) gets the same final evaluation as the end of training: 5000 images
from fixed noise (seed 999), reward, held-out ViT accuracy, class shares, FID-5k, precision and recall against the 5
target classes. Results go to <run>/snaps/eval.json; finished snapshots are skipped, so it is safe to re-run.

table: frontier.csv (every point), frontier.md (per method: FID and training calls where the run first reaches a given
reward, interpolated linearly between snapshots, mean ± std over seeds), frontier.png (FID and recall against reward
for every run, with best-of-N and the conditional ceiling from reference_baselines.py if --refs is given; and reward
against training calls).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common import EvalClassifier, RewardClassifier
from ctm_backend import load_ctm
from ctm_lora import add_lora, load_lora
from train_lora import Env, evaluate

ROOT = Path(__file__).resolve().parent.parent
N_IMG, BATCH, SEED = 5000, 125, 999  # as the final evaluation of train_lora.py and train_refl.py
TARGETS = (0.6, 0.7, 0.75, 0.8, 0.85)


def setting(cfg):
    """(kind, fp32, jumps, gamma, rank) of a run. train_refl.py runs have no "reward" key and train in fp32."""
    refl = "reward" not in cfg
    return cfg.get("kind", "uncond"), refl or cfg.get("fp32", False), cfg["jumps"], cfg["gamma"], cfg["rank"]


def measure(env, Q, E):
    from ctm_baselines import fid_prc
    d, u8 = evaluate(env, Q, E, N_IMG, BATCH, seed=SEED)
    d.update(n=N_IMG, **fid_prc(u8, "sel5"))
    return d


def base(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "base.json").exists():
        print("base: already done")
        return
    net = load_ctm("uncond", use_fp16=True)
    add_lora(net, 8)  # B = 0: the original network, run the same way as the fine-tuned ones
    d = measure(Env(net, "uncond", 4, 0.5), RewardClassifier(), EvalClassifier())
    json.dump({"epoch": 0, "calls": 0, **d}, open(out / "base.json", "w"), indent=2)
    print(f"base {json.dumps({k: round(v, 4) for k, v in d.items()})}", flush=True)


def run(a):
    d = Path(a.dir)
    cfg = json.load(open(d / "config.json"))
    snaps = sorted((d / "snaps").glob("e*.pt"))
    if not snaps:
        raise SystemExit(f"{d}: no snapshots (train with --snap_every)")
    res_path = d / "snaps" / "eval.json"
    res = json.load(open(res_path)) if res_path.exists() else {}
    todo = [s for s in snaps if s.stem not in res]
    if not todo:
        print(f"{d.name}: all {len(snaps)} snapshots done")
        return
    kind, fp32, jumps, gamma, rank = setting(cfg)
    net = load_ctm(kind, use_fp16=not fp32)
    add_lora(net, rank)
    env = Env(net, kind, jumps, gamma)
    Q, E = RewardClassifier(), EvalClassifier()
    for s in todo:
        snap = torch.load(s, map_location="cpu", weights_only=False)  # written by train_lora.snapshot
        load_lora(net, snap["lora"])
        r = {"epoch": snap["epoch"], "calls": snap["calls"], **measure(env, Q, E)}
        res[s.stem] = r
        json.dump(res, open(res_path.with_suffix(".tmp"), "w"), indent=2)
        res_path.with_suffix(".tmp").replace(res_path)
        print(f"{d.name} {s.stem}: reward {r['p_reward']:.3f}, FID {r['fid']:.1f}, recall {r['recall']:.3f}", flush=True)


def first_reach(pts, target, col):
    """col (FID, calls, ...) where the reward first reaches target, linear between snapshots; None if never."""
    pts = pts.sort_values("epoch")
    r, v = pts["p_reward"].tolist(), pts[col].tolist()
    for i in range(1, len(r)):
        if r[i - 1] < target <= r[i]:
            w = (target - r[i - 1]) / (r[i] - r[i - 1])
            return v[i - 1] + w * (v[i] - v[i - 1])
    return None


def table(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(a.out)
    b = json.load(open(root / "base.json")) if (root / "base.json").exists() else None
    rows = []
    for f in sorted(root.glob("*/snaps/eval.json")):
        cfg = json.load(open(f.parent.parent / "config.json"))
        pts = [{"run": cfg["name"], "seed": cfg["seed"], **v} for v in json.load(open(f)).values()]
        if b:
            pts.append({"run": cfg["name"], "seed": cfg["seed"], **b})
        rows += pts
    if not rows:
        raise SystemExit(f"no evaluated snapshots in {root}")
    df = pd.DataFrame(rows).sort_values(["run", "seed", "epoch"])
    df.to_csv(root / "frontier.csv", index=False)

    lines = ["# Reward against quality along training", "",
             "Made by `experiments/eval_frontier.py table`. Each run is evaluated at its snapshots (5000 images, fixed "
             "noise). A cell is the value where the run first reaches the reward in the column, interpolated between "
             "snapshots; mean ± std over the seeds that reach it (their number in brackets when not all do); - if "
             "none does." + (" Epoch 0 is the original CTM." if b else ""), ""]
    for col, title, dec, scale in [("fid", "FID-5k at equal reward (lower is better)", 1, 1),
                                   ("recall", "Recall at equal reward (higher is better)", 3, 1),
                                   ("calls", "Training network calls (thousands) to reach the reward", 0, 1e3)]:
        lines += [f"## {title}", "", "| Run | Seeds | " + " | ".join(f"reward {t}" for t in TARGETS) + " |",
                  "|---" * (len(TARGETS) + 2) + "|"]
        for name, g in df.groupby("run"):
            seeds = [p for _, p in g.groupby("seed")]
            cells = []
            for t in TARGETS:
                v = pd.Series([x for x in (first_reach(p, t, col) for p in seeds) if x is not None], dtype=float) / scale
                if v.empty:
                    cells.append("-"); continue
                c = f"{v.mean():.{dec}f}" + (f" ± {v.std():.{dec}f}" if len(v) > 1 else "")
                cells.append(c + (f" ({len(v)})" if len(v) < len(seeds) else ""))
            lines.append(f"| {name} | {len(seeds)} | " + " | ".join(cells) + " |")
        lines.append("")
    (root / "frontier.md").write_text("\n".join(lines))
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    colors = {}
    for (name, seed), g in df.groupby(["run", "seed"]):
        c = colors.setdefault(name, f"C{len(colors) % 10}")
        lab = name if seed == g["seed"].min() and name not in [h.get_label() for h in axes[0].lines] else None
        axes[0].plot(g["p_reward"], g["fid"], "o-", color=c, ms=3, lw=1, alpha=0.8, label=lab)
        axes[1].plot(g["p_reward"], g["recall"], "o-", color=c, ms=3, lw=1, alpha=0.8)
        axes[2].plot(g["calls"] / 1e3, g["p_reward"], "o-", color=c, ms=3, lw=1, alpha=0.8)
    if a.refs and Path(a.refs).exists():
        refs = json.load(open(a.refs))
        for sampler, style in [("1jump", "k--"), ("4jump", "k:")]:
            pts = sorted((r for r in refs.values() if r["kind"] == "best_of" and r["sampler"] == sampler),
                         key=lambda r: r["N"])
            for ax, col in [(axes[0], "fid"), (axes[1], "recall")]:
                ax.plot([r["p_reward"] for r in pts], [r[col] for r in pts], style, lw=1.2,
                        label=f"best of N ({sampler}, no training)" if ax is axes[0] else None)
        for r in refs.values():
            if r["kind"] == "ceiling" and r["sampler"] == "4jump":
                for ax, col in [(axes[0], "fid"), (axes[1], "recall")]:
                    ax.plot(r["p_reward"], r[col], "k*", ms=12, label="conditional CTM (ceiling)" if ax is axes[0] else None)
    axes[0].set_ylim(0, min(100, df["fid"].max() * 1.05))
    for ax, (x, y) in zip(axes, [("reward", "FID-5k (lower is better)"), ("reward", "recall"),
                                 ("training network calls (thousands)", "reward")]):
        ax.set_xlabel(x); ax.set_ylabel(y); ax.grid(alpha=0.3)
    axes[0].set_title("Quality against reward"); axes[1].set_title("Diversity against reward")
    axes[2].set_title("Reward against training cost")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "frontier.png", dpi=160)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["base", "run", "table"])
    ap.add_argument("--out", default=str(ROOT / "results_ctm" / "frontier"))
    ap.add_argument("--dir", help="run mode: one run folder with snaps/")
    ap.add_argument("--refs", default=str(ROOT / "results_ctm" / "baselines_extra" / "references" / "references.json"))
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    if args.mode == "run" and not args.dir:
        raise SystemExit("run needs --dir")
    {"base": base, "run": run, "table": table}[args.mode](args)
