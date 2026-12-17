"""Step 2 of the final plan (RQ1 on a real CTM): does the reward of an intermediate clean estimate predict the reward of
the final image? No training.

  python experiments/ctm_reliability.py run       # both models, about 10 min each on a 2080 Ti
  python experiments/ctm_reliability.py report    # results_ctm/reliability.md and fig_reliability_ctm.png

At every state x_t of a sampling path we score two clean estimates from the same network with the reward classifier:
  * jump:     x̂₀ = G(x_t, t, σ_min), CTM's jump to the end point. This is what our dense reward would use.
  * denoiser: g(x_t, t, t), the posterior mean, the kind of estimate EDM gives (the midterm's dense reward).
Both are compared with the final image of the same path:
  agreement    share of images whose most likely class is already the final one
  target_corr  correlation of P(target class) with its final value
and for the dense reward itself, dq_mean and dq_std: mean and spread of P(target) at the next state minus P(target) here.
A perfect CTM with γ = 0 stays on one ODE path, so its x̂₀ never changes and every dense reward is zero. Only γ > 0 (fresh
noise) gives the steps something to be rewarded for, so we also measure the 4-jump paths planned for fine-tuning at
several γ.

At the last state before the end, jump is the final image by definition, so its agreement there is always 1.
`run` saves after every path type and skips finished ones.
"""
import argparse
import json
from pathlib import Path

import torch

from common import DEVICE, NUM_TASKS, SELECTED_INDICES, RewardClassifier
from ctm_backend import SIGMA_MIN, CTMSampler, ctm_sigmas, load_ctm
from edm_analysis import _reliability_rows

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results_ctm"
PATHS = {  # name: (jumps, γ). 17 jumps visit all 18 noise levels CTM was trained on
    "17 jumps, γ=0": (17, 0.0),
    "4 jumps, γ=0": (4, 0.0),
    "4 jumps, γ=0.5": (4, 0.5),
    "4 jumps, γ=1": (4, 1.0),
}


@torch.no_grad()
def follow(net, Q, jumps, gamma, n, batch, seed):
    """Class probabilities along n paths: two tensors (jumps + 1, n, 10), and the target labels.
    Entry k < jumps scores the clean estimate at state k, the last entry scores the final image."""
    sampler = CTMSampler(net, ctm_sigmas(jumps))
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    sel = torch.tensor(SELECTED_INDICES, device=DEVICE)
    P_jump, P_den, labs = [], [], []
    for start in range(0, n, batch):
        B = min(batch, n - start)
        lab = sel[torch.arange(start, start + B, device=DEVICE) % NUM_TASKS]
        sampler.set_labels(lab)
        x, idx = sampler.init_noise(B, gen)
        pj, pd = [], []
        for _ in range(jumps):
            t = sampler.sigmas[idx]
            x0 = sampler.G(x, t, torch.full_like(t, SIGMA_MIN))
            pj.append(Q.probs(x0))
            pd.append(Q.probs(net.denoiser(x, t, lab if sampler.cond else None)))
            x, idx = sampler.step(x, idx, x0, None, torch.full((B,), gamma, device=DEVICE), torch.ones_like(idx))
        assert int(idx.max()) == 0
        final = Q.probs(x)
        P_jump.append(torch.stack(pj + [final]).cpu())
        P_den.append(torch.stack(pd + [final]).cpu())
        labs.append(lab.cpu())
    return torch.cat(P_jump, 1), torch.cat(P_den, 1), torch.cat(labs)


def summarize(P_jump, P_den, lab, sigmas):
    rows = []
    stats = {"jump": _reliability_rows(P_jump, lab), "denoiser": _reliability_rows(P_den, lab)}
    ar = torch.arange(len(lab))
    for k in range(len(P_jump) - 1):
        row = {"state": k, "sigma": float(sigmas[k])}
        for name, P in [("jump", P_jump), ("denoiser", P_den)]:
            row[f"{name}_agreement"] = stats[name][k]["agreement"]
            row[f"{name}_target_corr"] = stats[name][k]["target_corr"]
            dq = P[k + 1][ar, lab] - P[k][ar, lab]
            row[f"{name}_dq_mean"], row[f"{name}_dq_std"] = float(dq.mean()), float(dq.std())
        rows.append(row)
    return rows


def run(a):
    OUT.mkdir(exist_ok=True)
    path = OUT / "reliability.json"
    res = json.load(open(path)) if path.exists() else {}
    Q = RewardClassifier()
    for kind in a.kind:
        net = None
        for name, (jumps, gamma) in PATHS.items():
            if res.get(kind, {}).get(name, {}).get("n") == a.n:
                continue
            net = net or load_ctm(kind)
            P_jump, P_den, lab = follow(net, Q, jumps, gamma, a.n, a.batch, seed=11)
            sig = ctm_sigmas(jumps).flip(0)
            res.setdefault(kind, {})[name] = {
                "n": a.n, "final_p_target": float(P_jump[-1][torch.arange(len(lab)), lab].mean()),
                "rows": summarize(P_jump, P_den, lab, sig)}
            json.dump(res, open(path, "w"), indent=2)
            first = res[kind][name]["rows"][0]
            print(f"{kind}, {name}: at pure noise the jump estimate already has the final class in "
                  f"{100 * first['jump_agreement']:.0f} % of images, the denoiser in {100 * first['denoiser_agreement']:.0f} %",
                  flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.load(open(OUT / "reliability.json"))
    edm_path = ROOT / "results_edm" / "reward_reliability_edm.json"
    edm = json.load(open(edm_path)) if edm_path.exists() else {}
    kinds = [k for k in ["cond", "uncond"] if k in res]

    lines = ["# RQ1 on CTM: are intermediate rewards reliable?", "",
             "Made by `experiments/ctm_reliability.py report`. Agreement: share of images whose class under the reward "
             "classifier is already the final one. Correlation: P(target) now against P(target) of the final image. "
             "ΔP: the dense reward of the next jump (without step cost), mean ± spread over images."]
    for kind in kinds:
        for name, r in res[kind].items():
            lines += ["", f"## {kind}, {name} ({r['n']} paths, final P(target) {r['final_p_target']:.3f})", "",
                      "| σ | Agreement: jump | Agreement: denoiser | Correlation: jump | Correlation: denoiser | ΔP: jump | ΔP: denoiser |",
                      "|---|---|---|---|---|---|---|"]
            for q in r["rows"]:
                cells = [f"{q['sigma']:.3g}"]
                cells += [f"{100 * q[f'{e}_agreement']:.0f} %" for e in ["jump", "denoiser"]]
                cells += [f"{q[f'{e}_target_corr']:.2f}" for e in ["jump", "denoiser"]]
                cells += [f"{q[f'{e}_dq_mean']:+.3f} ± {q[f'{e}_dq_std']:.3f}" for e in ["jump", "denoiser"]]
                lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "In the last row of each table the jump estimate is the final image itself, so 100 % there means nothing."]
    (OUT / "reliability.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, len(kinds), figsize=(5.4 * len(kinds), 3.8), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        rows = res[kind].get("17 jumps, γ=0", {}).get("rows", [])[:-1]
        s = [q["sigma"] for q in rows]
        ax.plot(s, [q["jump_agreement"] for q in rows], "o-", color="#2a78d6", label="CTM jump G(x_t, t, σ_min)")
        ax.plot(s, [q["denoiser_agreement"] for q in rows], "s-", color="#eb6834", label="CTM denoiser g(x_t, t, t)")
        if kind in edm:
            e = edm[kind][:-2]
            ax.plot([q["sigma"] for q in e], [q["ode_agreement"] for q in e], "--", color="#2a78d6", alpha=0.5,
                    label="EDM, ODE end point (midterm)")
            ax.plot([q["sigma"] for q in e], [q["agreement"] for q in e], "--", color="#eb6834", alpha=0.5,
                    label="EDM denoiser (midterm)")
        ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
        ax.set_title({"cond": "Conditional", "uncond": "Unconditional"}[kind])
        ax.set_xlabel("noise level σ (sampling goes →)")
    axes[0][0].set_ylabel("class of estimate = class of final image")
    axes[0][0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_reliability_ctm.png", dpi=170)
    print((OUT / "reliability.md").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--kind", choices=["cond", "uncond"], nargs="+", default=["cond", "uncond"])
    ap.add_argument("--n", type=int, default=2000, help="paths per model and path type (a multiple of 5)")
    ap.add_argument("--batch", type=int, default=250)
    a = ap.parse_args()
    run(a) if a.mode == "run" else report()
