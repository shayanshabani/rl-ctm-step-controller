"""Success and failure examples for the slides.

  * pairs:  the same starting noise through the best 4-call fixed schedule and the learned controller (η = 0.1),
            judged by the held-out ViT: where RL fixes a sample, where it breaks one, where both fail
  * traj:   learned rollouts step by step (x̂₀, chosen Δt, reward P(target) after every call)
  * fail:   the failure modes: a collapsed seed vs a healthy seed on the same noise, reward-judge disagreement on
            the conditional model, and reward hacking on the unconditional model

  CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/edm_examples.py
Writes results_edm/fig_examples_{pairs,traj,fail}.png and examples.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (DEVICE, DT_CHOICES, NUM_TASKS, SELECTED_CLASSES, SELECTED_INDICES, EvalClassifier,
                    NavigatorPolicy, RewardClassifier)
from edm_backend import BOTT_CH, TIME_DIM, EDMSampler, edm_sigmas, load_edm
from train_rl import DT_T, policy_act

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_edm"
CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SEL = torch.tensor(SELECTED_INDICES, device=DEVICE)
RUN, FIXED = "EA_T_eta1e-1_s0", (4, 1, 1, 4)  # learned NFE ≈ 4.2 vs the best 4-call fixed schedule
HEALTHY, STALLED = "EA_D_eta1e-1_s0", "EA_D_eta1e-1_s1"
B = 200  # per class
GREEN, RED = "#1b7f3b", "#c0392b"


def load_policy(run):
    pol = NavigatorPolicy(bottleneck_ch=BOTT_CH, time_dim=TIME_DIM, dt_classes=len(DT_CHOICES),
                          num_tasks=NUM_TASKS).to(DEVICE).eval()
    pol.load_state_dict(torch.load(RES / "runs" / run / "policy.pt", map_location=DEVICE)["policy"])
    return pol


@torch.no_grad()
def run_learned(sampler, Q, pol, x, idx, task):
    """Stochastic policy (as in the final evaluation); keeps x̂₀ and P(target) before every call and at the end."""
    n = x.shape[0]
    tgt = SEL[task]
    seqs, xs, ps = [[] for _ in range(n)], [], []
    for _ in range(10):
        x0, _, bott, te = sampler.features(x, idx)
        xs.append(x0.cpu())
        ps.append(Q.probs(x0)[torch.arange(n), tgt].cpu())
        active = idx > 0
        if not active.any():
            break
        _, dti, _ = policy_act(pol, bott, te, task, control_dt=1, control_omega=0)
        xn, idn = sampler.step(x, idx, x0, None, torch.zeros(n, device=DEVICE), DT_T[dti])
        for i in torch.nonzero(active)[:, 0].tolist():
            seqs[i].append(int(idx[i] - idn[i]))  # effective step (the last one is clamped at σ = 0)
        x = torch.where(active.view(-1, 1, 1, 1), xn, x)
        idx = torch.where(active, idn, idx)
    while len(xs) < 11:  # same length for every class batch
        xs.append(xs[-1])
        ps.append(ps[-1])
    return x, seqs, torch.stack(xs, 1), torch.stack(ps, 1)


@torch.no_grad()
def run_fixed(sampler, x, idx, seq):
    for dt in seq:
        x0, _, _, _ = sampler.features(x, idx)
        x, idx = sampler.step(x, idx, x0, None, torch.zeros(x.shape[0], device=DEVICE),
                              torch.full_like(idx, dt))
    return x


def judge(E, Q, x, task):
    pe, pq = E.probs(x), Q.probs(x)
    tgt = SEL[task]
    return {"pred": pe.argmax(-1).cpu(), "p_judge": pe[torch.arange(len(x)), tgt].cpu(),
            "p_reward": pq[torch.arange(len(x)), tgt].cpu(), "ok": (pe.argmax(-1) == tgt).cpu()}


def img(ax, x):
    ax.imshow(((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy(), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def verdict(ax, pred, ok, extra=""):
    ax.set_xlabel(("✓ " if ok else "✗ ") + CIFAR[pred] + extra, fontsize=10, color=GREEN if ok else RED, labelpad=2)


def pick(mask, score, task, k):
    """Up to k indices where mask holds, one per class first (best score), then the rest."""
    idx = torch.nonzero(mask)[:, 0]
    idx = idx[torch.argsort(-score[idx])]
    first = [int(i) for c in range(NUM_TASKS) for i in idx[task[idx] == c][:1]]
    rest = [int(i) for i in idx if int(i) not in first]
    return (first + rest)[:k]


def main():
    torch.manual_seed(0)
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    Q, E = RewardClassifier(), EvalClassifier()
    pols = {r: load_policy(r) for r in [RUN, HEALTHY, STALLED]}

    # ---- same noise through every sampler ----
    data = {k: {"x": [], "seq": [], "xs": [], "ps": []} for k in pols}
    fixed_x, tasks = [], []
    for c in range(NUM_TASKS):
        task = torch.full((B,), c, device=DEVICE, dtype=torch.long)
        sampler.set_labels(SEL[task])
        x_T, idx_T = sampler.init_noise(B, torch.Generator(device=DEVICE).manual_seed(7000 + c))
        sampler.gen = None
        for r, pol in pols.items():
            x, seqs, xs, ps = run_learned(sampler, Q, pol, x_T.clone(), idx_T.clone(), task)
            data[r]["x"].append(x)
            data[r]["seq"] += seqs
            if r == RUN:
                data[r]["xs"].append(xs)
                data[r]["ps"].append(ps)
        fixed_x.append(run_fixed(sampler, x_T.clone(), idx_T.clone(), FIXED))
        tasks.append(task)
    task = torch.cat(tasks)
    ev = {r: judge(E, Q, torch.cat(d["x"]), task) for r, d in data.items()}
    fx = torch.cat(fixed_x)
    ev_f = judge(E, Q, fx, task)
    imgs = {r: torch.cat(d["x"]).cpu() for r, d in data.items()}
    fx, task = fx.cpu(), task.cpu()
    nfe = {r: torch.tensor([len(s) for s in d["seq"]]).float() for r, d in data.items()}

    L, F = ev[RUN]["ok"], ev_f["ok"]
    wins, losses, both = L & ~F, ~L & F, ~L & ~F
    hack_c = (ev[RUN]["p_reward"] > 0.9) & ~L
    stall_bad = ev[HEALTHY]["ok"] & ~ev[STALLED]["ok"]
    stats = {
        "n": len(task), "fixed": list(FIXED), "learned_run": RUN,
        "acc_fixed": float(F.float().mean()), "acc_learned": float(L.float().mean()),
        "nfe_learned": float(nfe[RUN].mean()),
        "learned_fixes": int(wins.sum()), "learned_breaks": int(losses.sum()), "both_wrong": int(both.sum()),
        "both_wrong_by_class": {SELECTED_CLASSES[c]: int((both & (task == c)).sum()) for c in range(NUM_TASKS)},
        "reward_confident_judge_wrong": int(hack_c.sum()),
        # learned accuracy and outcome vs fixed, by the size of the learned path's last jump
        "by_last_jump": {str(j): {"n": int(m.sum()), "acc": float(L[m].float().mean()), "fixes": int((wins & m).sum()),
                                  "breaks": int((losses & m).sum())}
                         for j in sorted({s[-1] for s in data[RUN]["seq"]})
                         for m in [torch.tensor([s[-1] == j for s in data[RUN]["seq"]])]},
        "distinct_schedules": len({tuple(s) for s in data[RUN]["seq"]}),
        "healthy": {"run": HEALTHY, "acc": float(ev[HEALTHY]["ok"].float().mean()), "nfe": float(nfe[HEALTHY].mean())},
        "stalled": {"run": STALLED, "acc": float(ev[STALLED]["ok"].float().mean()), "nfe": float(nfe[STALLED].mean()),
                    "nfe_by_class": {SELECTED_CLASSES[c]: float(nfe[STALLED][task == c].mean())
                                     for c in range(NUM_TASKS)},
                    "acc_by_class": {SELECTED_CLASSES[c]: float(ev[STALLED]["ok"][task == c].float().mean())
                                     for c in range(NUM_TASKS)}},
    }

    # ---- figure 1: pairs on the same noise ----
    groups = [("RL fixes it", wins, ev[RUN]["p_judge"]),
              ("RL breaks it", losses, ev_f["p_judge"]),
              ("Both fail", both, -ev[RUN]["p_judge"])]
    K = 5
    fig = plt.figure(figsize=(16, 2.6))
    gs = fig.add_gridspec(2, 3 * K + 2, width_ratios=([1] * K + [0.35]) * 2 + [1] * K, hspace=0.6, wspace=0.25)
    for gi, (title, mask, score) in enumerate(groups):
        sel = pick(mask, score, task, K)
        col0 = gi * (K + 1)
        for j, i in enumerate(sel):
            a = fig.add_subplot(gs[0, col0 + j])
            img(a, fx[i])
            verdict(a, int(ev_f["pred"][i]), bool(F[i]))
            a.set_title(SELECTED_CLASSES[task[i]], fontsize=11, pad=3)
            if j == 0:
                a.set_ylabel("fixed\n4·1·1·4", fontsize=10)
            b = fig.add_subplot(gs[1, col0 + j])
            img(b, imgs[RUN][i])
            verdict(b, int(ev[RUN]["pred"][i]), bool(L[i]), "\n" + "·".join(map(str, data[RUN]["seq"][i])))
            if j == 0:
                b.set_ylabel("learned", fontsize=10)
        n = int(mask.sum())
        x_mid = (gs[0, col0].get_position(fig).x0 + gs[0, col0 + K - 1].get_position(fig).x1) / 2
        fig.text(x_mid, 0.99, f"{title}  ({n} of {len(task)})", ha="center", va="top", fontsize=13,
                 fontweight="bold")
    plt.savefig(RES / "fig_examples_pairs.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: learned rollouts step by step ----
    xs = torch.cat(data[RUN]["xs"])
    ps = torch.cat(data[RUN]["ps"])
    lens = torch.tensor([len(s) for s in data[RUN]["seq"]])
    rows = []
    for want_len, want_ok in [(5, True), (3, True), (4, False)]:
        m = (lens == want_len) & (L == want_ok)
        if m.any():
            i = int(torch.nonzero(m)[torch.argmax(ev[RUN]["p_judge"][m] if want_ok else -ev[RUN]["p_judge"][m])])
            rows.append(i)
    cols = int(lens[rows].max()) + 1
    fig, axes = plt.subplots(len(rows), cols, figsize=(1.75 * cols, 2.05 * len(rows)), squeeze=False)
    sig = edm_sigmas().cpu()
    for r, i in enumerate(rows):
        seq = data[RUN]["seq"][i]
        level = 10
        for k in range(cols):
            a = axes[r, k]
            if k > len(seq):
                a.axis("off")
                continue
            img(a, xs[i, k])
            if k < len(seq):
                a.set_title(f"σ={sig[level]:.3g}  →  Δt={seq[k]}", fontsize=9, pad=3)
                a.set_xlabel(f"P(target) {ps[i, k]:.2f}", fontsize=9, labelpad=2)
                level -= seq[k]
            else:
                a.set_title("final sample", fontsize=9, pad=3)
                verdict(a, int(ev[RUN]["pred"][i]), bool(L[i]), f"  (P {ps[i, k]:.2f})")
            if k == 0:
                a.set_ylabel(f"target:\n{SELECTED_CLASSES[task[i]]}", fontsize=10)
    plt.tight_layout()
    plt.savefig(RES / "fig_examples_traj.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 3: failure modes ----
    unc = torch.load(RES / "runs" / "UAG_D_eta1e-2_s0" / "final_samples.pt")
    ux, ut = unc["images"][:: 10].to(DEVICE), unc["task"][:: 10].to(DEVICE)
    ev_u = judge(E, Q, ux, ut)
    ux, ut = ux.cpu(), ut.cpu()
    stats["uncond_hacked"] = {"run": "UAG_D_eta1e-2_s0", "n": len(ut),
                              "p_reward": float(ev_u["p_reward"].mean()),
                              "p_reward_max": float(ev_u["p_reward"].max()), "acc_judge": float(ev_u["ok"].float().mean())}
    K = 4
    fig = plt.figure(figsize=(16, 2.9))
    gs = fig.add_gridspec(2, 3 * K + 2, width_ratios=([1] * K + [0.35]) * 2 + [1] * K, hspace=0.6, wspace=0.25)

    def header(col0, text):
        x_mid = (gs[0, col0].get_position(fig).x0 + gs[0, col0 + K - 1].get_position(fig).x1) / 2
        fig.text(x_mid, 0.99, text, ha="center", va="top", fontsize=13, fontweight="bold")

    # (a) collapsed vs healthy seed, same noise
    sel = pick(stall_bad, ev[HEALTHY]["p_judge"], task, K)
    for j, i in enumerate(sel):
        a = fig.add_subplot(gs[0, j])
        img(a, imgs[HEALTHY][i])
        verdict(a, int(ev[HEALTHY]["pred"][i]), True, "\n" + "·".join(map(str, data[HEALTHY]["seq"][i])))
        a.set_title(SELECTED_CLASSES[task[i]], fontsize=11, pad=3)
        b = fig.add_subplot(gs[1, j])
        img(b, imgs[STALLED][i])
        verdict(b, int(ev[STALLED]["pred"][i]), False, "\n" + "·".join(map(str, data[STALLED]["seq"][i])))
        if j == 0:
            a.set_ylabel("seed 0", fontsize=10)
            b.set_ylabel("seed 1\n(collapsed)", fontsize=10)
    header(0, "Collapse: dense reward, η = 0.1")
    # (b) conditional: judge wrong, highest reward first
    sel = torch.argsort(-torch.where(~L, ev[RUN]["p_reward"], -1.0))[: 2 * K].tolist()
    for j, i in enumerate(sel):
        a = fig.add_subplot(gs[j // K, K + 1 + j % K])
        img(a, imgs[RUN][i])
        verdict(a, int(ev[RUN]["pred"][i]), False, f"\nreward {ev[RUN]['p_reward'][i]:.2f}")
        a.set_title(SELECTED_CLASSES[task[i]], fontsize=10, pad=3)
    header(K + 1, f"Judge says no, reward says yes")
    # (c) unconditional: hacked reward
    sel = torch.argsort(-ev_u["p_reward"])[: 2 * K].tolist()
    for j, i in enumerate(sel):
        a = fig.add_subplot(gs[j // K, 2 * K + 2 + j % K])
        img(a, ux[i])
        verdict(a, int(ev_u["pred"][i]), bool(ev_u["ok"][i]), f"\nreward {ev_u['p_reward'][i]:.2f}")
        a.set_title(SELECTED_CLASSES[ut[i]], fontsize=10, pad=3)
    header(2 * K + 2, "Reward hacking: unconditional EDM")
    plt.savefig(RES / "fig_examples_fail.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    json.dump(stats, open(RES / "examples.json", "w"), indent=2)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
