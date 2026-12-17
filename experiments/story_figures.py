"""Figures for the background part of the deck.

  * fig_story_noise.png:  a CIFAR-10 image noised to σ = 80 (training), and an EDM path from σ = 80 back to data
  * fig_story_nfe.png:    the same noise sampled with 1, 2, 3, 5 and 10 network calls (best fixed schedule each)
  * fig_story_{diffusion,cm,ctm,rl}.png: schematic paths from noise to data for each sampler family

  CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/story_figures.py
"""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_edm"
INK, BLUE, ORANGE, MUTED = "#141B2D", "#2A78D6", "#EB6834", "#8A8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm"})


def show(ax, x):
    ax.imshow(((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


@torch.no_grad()
def images():
    from common import DEVICE, SELECTED_INDICES
    from edm_backend import EDMSampler, edm_sigmas, load_edm
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    sig = sampler.sigmas.cpu()
    levels = [0, 4, 5, 6, 8, 10]  # σ = 0, 0.47, 1.5, 4.1, 21, 80

    # forward: real test image + noise; reverse: one 10-call EDM path
    d = pickle.load(open(ROOT / "data" / "cifar-10-batches-py" / "test_batch", "rb"), encoding="bytes")
    cars = [i for i, l in enumerate(d[b"labels"][:300]) if l == 1]
    imgs = torch.tensor(d[b"data"][cars]).view(-1, 3, 32, 32).float() / 127.5 - 1
    x0 = imgs[int((imgs - imgs.mean(1, keepdim=True)).abs().mean((1, 2, 3)).argmax())]  # the most colourful car
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(3, 32, 32, generator=g)
    lab = torch.tensor([1], device=DEVICE)
    sampler.set_labels(lab)
    x, idx = sampler.init_noise(1, torch.Generator(device=DEVICE).manual_seed(4))
    path = {10: x[0].clone()}
    for _ in range(10):
        xh, _, _, _ = sampler.features(x, idx)
        x, idx = sampler.step(x, idx, xh, None, torch.zeros(1, device=DEVICE), torch.ones_like(idx))
        path[int(idx)] = x[0].clone()
    fig, axes = plt.subplots(2, len(levels), figsize=(1.6 * len(levels), 3.75))
    for j, lv in enumerate(levels):
        s = float(sig[lv])
        # shown divided by sqrt(1 + σ²) so the noisy images stay in the display range
        show(axes[0, j], (x0 + s * noise) / (1 + s ** 2) ** 0.5)
        show(axes[1, len(levels) - 1 - j], path[lv].cpu() / (1 + s ** 2) ** 0.5)
        axes[0, j].set_title(f"σ = {s:.2g}", fontsize=11)
        axes[1, len(levels) - 1 - j].set_title(f"σ = {s:.2g}", fontsize=11)
    axes[0, 0].set_ylabel("training:\nadd noise →", fontsize=11, color=BLUE)
    axes[1, 0].set_ylabel("sampling:\nremove it →", fontsize=11, color=ORANGE)
    plt.tight_layout(h_pad=1.2)
    plt.savefig(RES / "fig_story_noise.png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)

    # quality vs number of calls: the best fixed schedule at each NFE, same noise
    # the 226-schedule screen, the same numbers as the deck's fixed-schedule slide
    full = json.load(open(RES / "schedules_screen_cond.json"))
    nfes = [1, 2, 3, 5, 10]
    best = {n: max([r for r in full if r["nfe"] == n], key=lambda r: r["acc_eval"]) for n in nfes}
    classes = [(0, "airplane"), (1, "automobile"), (3, "cat"), (6, "frog")]
    sel = torch.tensor([c for c, _ in classes], device=DEVICE)
    fig, axes = plt.subplots(len(classes), len(nfes), figsize=(1.45 * len(nfes), 1.5 * len(classes) + 0.6))
    for j, n in enumerate(nfes):
        sampler.set_labels(sel)
        xs, _ = sampler.sample_fixed(len(classes), best[n]["schedule"],
                                     generator=torch.Generator(device=DEVICE).manual_seed(21))
        for i in range(len(classes)):
            show(axes[i, j], xs[i])
        axes[0, j].set_title(f"{n} call{'s' if n > 1 else ''}", fontsize=11)
        axes[-1, j].set_xlabel(f"{100 * best[n]['acc_eval']:.0f}% correct", fontsize=10, color=INK)
    for i, (_, name) in enumerate(classes):
        axes[i, 0].set_ylabel(name, fontsize=10)
    plt.tight_layout(h_pad=0.4, w_pad=0.4)
    plt.savefig(RES / "fig_story_nfe.png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)


def schematics():
    """Abstract picture: one probability-flow ODE path from noise (left) to data (right)."""
    t = np.linspace(0, 1, 200)
    px = 0.08 + 0.84 * t
    py = 0.62 + 0.22 * np.sin(2.6 * t + 0.4) - 0.28 * t

    def at(u):
        i = int(round(u * 199))
        return px[i], py[i]

    def base(title):
        fig, ax = plt.subplots(figsize=(4.4, 2.9))
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.14, 1)
        ax.axis("off")
        ax.add_patch(plt.Circle((0.08, at(0)[1]), 0.07, color="#D9DCE3", zorder=0))
        ax.add_patch(plt.Circle((0.92, at(1)[1]), 0.05, color="#F7D9CC", zorder=0))
        ax.plot(px, py, color=MUTED, lw=1.4, ls=(0, (4, 3)), zorder=1)
        ax.text(0.08, at(0)[1] - 0.15, "noise\n$\\sigma = 80$", ha="center", va="top", fontsize=11, color=INK)
        ax.text(0.92, at(1)[1] - 0.12, "data\n$\\sigma = 0$", ha="center", va="top", fontsize=11, color=INK)
        ax.set_title(title, fontsize=13, color=INK, loc="left")
        return fig, ax

    def arrow(ax, u, v, color, lw=2.0, rad=0.0, ls="-"):
        ax.add_patch(FancyArrowPatch(at(u), at(v), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                     connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=3))

    def dot(ax, u, color=INK, s=28):
        ax.scatter(*at(u), s=s, color=color, zorder=4)

    # diffusion: many small solver steps
    fig, ax = base("Diffusion: many small steps")
    us = np.linspace(0, 1, 13)
    for a, b in zip(us[:-1], us[1:]):
        arrow(ax, a, b, BLUE, lw=1.6)
        dot(ax, a, s=14)
    ax.text(0.5, -0.1, "each arrow = one network call", ha="center", fontsize=11, color=BLUE)
    fig.savefig(RES / "fig_story_diffusion.png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)

    # consistency model: every point maps straight to the end; multi-step re-noises
    fig, ax = base("Consistency model: jump to the end")
    for u in [0.0, 0.3, 0.55, 0.78]:
        dot(ax, u)
        arrow(ax, u, 1.0, ORANGE, rad=-0.25)
    ax.text(0.5, -0.1, "any point → clean image in one call", ha="center", fontsize=11, color=ORANGE)
    fig.savefig(RES / "fig_story_cm.png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)

    # CTM: any point to any earlier point
    fig, ax = base("CTM: jump from any $t$ to any $s$")
    for u, v, c in [(0.0, 0.42, BLUE), (0.42, 0.66, BLUE), (0.66, 1.0, BLUE), (0.0, 1.0, ORANGE),
                    (0.42, 1.0, ORANGE)]:
        dot(ax, u)
        arrow(ax, u, v, c, rad=-0.3 if c == ORANGE else -0.15)
    ax.text(0.5, -0.1, "blue: jumps along the path · orange: $\\hat{x}_0 = G(x_t, t, 0)$", ha="center",
            fontsize=10.5, color=INK)
    fig.savefig(RES / "fig_story_ctm.png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)

    # ours: a policy picks every jump, and Q scores the clean estimate at every state
    fig, ax = base("RL-CTM: a policy picks every jump")
    stops = [0.0, 0.38, 0.6, 1.0]
    for k, (u, v) in enumerate(zip(stops[:-1], stops[1:])):
        dot(ax, u)
        arrow(ax, u, v, BLUE, rad=-0.15)
        mx, my = at((u + v) / 2)
        ax.text(mx, my + 0.17, f"$a_{k}$", ha="center", fontsize=13, color=BLUE)
        if k:  # below the path, where it is empty
            ax.text(at(u)[0], at(u)[1] - 0.07, f"$Q(\\hat{{x}}_0)$", ha="center", va="top", fontsize=10.5,
                    color=ORANGE)
    ax.text(0.5, -0.1, "action = where to jump next · reward from $Q$", ha="center", fontsize=11, color=INK)
    fig.savefig(RES / "fig_story_rl.png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    schematics()
    images()
