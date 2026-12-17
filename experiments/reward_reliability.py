"""RQ1 pilot: how reliable is Q(x0_hat) at intermediate noise levels?

For N trajectories of the fixed 10-step schedule (no RL), score x0_hat at every step with the
reward classifier and compare with the final image:
  * agreement  = P[argmax Q(x0_hat_k) == argmax Q(x_final)]
  * corr       = mean over classes of Pearson corr(Q_c(x0_hat_k), Q_c(x_final)) across samples
Also saves a figure of x and x0_hat along a 3-step trajectory (results/fig_trajectory.png).
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision

from common import DEVICE, T_STEPS, RewardClassifier, Sampler, karras_sigmas, load_base_model, set_seed

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


@torch.no_grad()
def trajectory(sampler, B, dt_seq, g):
    x, idx = sampler.init_noise(B, g)
    xs, x0s, sig = [x], [], []
    for dt in dt_seq + [0]:
        x0, eps, _, _ = sampler.features(x, idx)
        x0s.append(x0)
        sig.append(float(sampler.sigmas[idx[0]]))
        if dt == 0:
            break
        x, idx = sampler.step(x, idx, x0, eps, torch.zeros(B, device=DEVICE),
                              torch.full((B,), dt, device=DEVICE, dtype=torch.long))
        xs.append(x)
    return xs, x0s, sig


def main():
    set_seed(0)
    model = load_base_model(OUT / "base_unet32_eps_25k.pt")
    Q = RewardClassifier()

    # 1) trajectory picture for the 3-step teacher schedule (Δt = 4, 4, 2)
    fig, axes = plt.subplots(1, 1, figsize=(6.4, 3.8))
    for ax, (name, sig) in zip([axes], [("noise index 10 → 6 → 2 → 0", karras_sigmas(T_STEPS))]):
        g = torch.Generator(device=DEVICE).manual_seed(3)
        xs, x0s, sg = trajectory(Sampler(model, sig), 5, [4, 4, 2], g)
        cols = []
        for k in range(len(xs)):
            cols += [xs[k], x0s[k]]
        grid = torch.stack(cols, 1).reshape(-1, 3, 32, 32)  # sample-major
        grid = torchvision.utils.make_grid((grid.clamp(-1, 1) + 1) / 2, nrow=len(cols), padding=2, pad_value=1)
        ax.imshow(grid.permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
        ax.set_xticks([(i + 0.5) * 34 for i in range(len(cols))])
        ax.set_xticklabels([f"x\nσ={sg[k]:.3g}" if j == 0 else "x̂₀\n" for k in range(len(xs)) for j in range(2)],
                           fontsize=9)
        ax.tick_params(length=0)
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(name, fontsize=11, loc="left")
    plt.tight_layout(h_pad=1.2)
    plt.savefig(OUT / "fig_trajectory.png", dpi=200, bbox_inches="tight")
    plt.close()

    if os.environ.get("FIG_ONLY"):
        return
    # 2) reliability of intermediate rewards along the fixed 10-step schedule
    sampler = Sampler(model, karras_sigmas(T_STEPS))
    g = torch.Generator(device=DEVICE).manual_seed(11)
    probs_k, sigmas = [], None
    for _ in range(8):
        _, x0s, sigmas = trajectory(sampler, 250, [1] * 10, g)
        probs_k.append(torch.stack([Q.probs(x0) for x0 in x0s]))  # (K+1, B, 10)
    P = torch.cat(probs_k, 1)  # (K+1, N, 10)
    final = P[-1]
    rows = []
    for k in range(P.shape[0]):
        agree = float((P[k].argmax(-1) == final.argmax(-1)).float().mean())
        pk, pf = P[k] - P[k].mean(0), final - final.mean(0)
        corr = (pk * pf).sum(0) / (pk.norm(dim=0) * pf.norm(dim=0) + 1e-8)
        rows.append({"step": k, "sigma": sigmas[k], "agreement": agree, "corr": float(corr.mean())})
    json.dump(rows, open(OUT / "reward_reliability.json", "w"), indent=2)
    for r in rows:
        print(r)

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    s = [r["sigma"] for r in rows[:-1]]
    ax.plot(s, [r["agreement"] for r in rows[:-1]], "o-", label="class agreement with final")
    ax.plot(s, [r["corr"] for r in rows[:-1]], "s-", label="corr. of class probs with final")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("noise level σ of the state x̂0 is computed from (sampling goes →)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("How early does Q(x̂0) predict the final image?", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT / "fig_reward_reliability.png", dpi=160)


if __name__ == "__main__":
    main()
