"""No-RL analysis of the pretrained EDM generators.

  python experiments/edm_analysis.py schedules     # every fixed schedule the controller can reach (226), conditional model
  python experiments/edm_analysis.py reliability   # RQ1: Q(x̂₀) reliability along 10-step paths, cond vs uncond
  python experiments/edm_analysis.py trajectory    # figure: x and x̂₀ along a 3-step path

Writes into results_edm/.
"""
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision

from common import DEVICE, DT_CHOICES, NUM_TASKS, SELECTED_INDICES, T_STEPS, EvalClassifier, RewardClassifier, set_seed, to_uint8
from edm_backend import EDMSampler, edm_sigmas, load_edm
from eval_fid import metrics

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results_edm"
SEL = torch.tensor(SELECTED_INDICES, device=DEVICE)


def all_schedules():
    """Every schedule the controller can produce: steps from DT_CHOICES, except that the last jump to σ = 0 may
    overshoot (it is clamped at 0), so its effective size is whatever is left. 175 exact + 51 such schedules."""
    seqs = {p + (T_STEPS - sum(p),) for n in range(T_STEPS) for p in itertools.product(DT_CHOICES, repeat=n)
            if sum(p) < T_STEPS}
    return sorted(seqs, key=lambda s: (len(s), s))


@torch.no_grad()
def sample_classes(sampler, seq, n_per_class, seed, Q=None, E=None):
    """n_per_class samples for each target class; returns uint8 images and per-sample P_reward / ViT hit."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    imgs, pq, hit = [], [], []
    for c in range(NUM_TASKS):
        left = n_per_class
        while left > 0:
            B = min(250, left)  # 500 ran out of memory next to two RL runs on an 11 GB card
            lab = SEL[torch.full((B,), c, device=DEVICE, dtype=torch.long)]
            sampler.set_labels(lab)
            x, _ = sampler.sample_fixed(B, list(seq), generator=g)
            imgs.append(to_uint8(x).cpu())
            if Q is not None:
                pq.append(Q.probs(x)[torch.arange(B), lab].cpu())
            if E is not None:
                hit.append((E.probs(x).argmax(-1) == lab).float().cpu())
            left -= B
    return torch.cat(imgs), (torch.cat(pq) if pq else None), (torch.cat(hit) if hit else None)


def schedules(kind="cond"):
    set_seed(0)
    sampler = EDMSampler(load_edm(kind), edm_sigmas())
    Q, E = RewardClassifier(), EvalClassifier()
    screen_path = OUT / f"schedules_screen_{kind}.json"
    rows = json.load(open(screen_path)) if screen_path.exists() else []
    done = {tuple(r["schedule"]) for r in rows}
    for seq in all_schedules():  # screen: 200 per class, accuracy and reward only
        if seq in done:
            continue
        _, pq, hit = sample_classes(sampler, seq, 200, seed=7, Q=Q, E=E)
        rows.append({"schedule": list(seq), "nfe": len(seq), "p_reward": float(pq.mean()), "acc_eval": float(hit.mean())})
        print(rows[-1], flush=True)
        json.dump(rows, open(screen_path, "w"), indent=2)
    # full evaluation (1000 per class, FID-5k) for the best 3 schedules by accuracy at each NFE, plus all of NFE <= 3
    pick = []
    for n in range(1, T_STEPS + 1):
        rn = sorted([r for r in rows if r["nfe"] == n], key=lambda r: -r["acc_eval"])
        pick += rn if n <= 3 else rn[:3]
    full_path = OUT / f"schedules_full_{kind}.json"
    full = json.load(open(full_path)) if full_path.exists() else []
    done = {tuple(r["schedule"]) for r in full}
    for r in pick:
        if tuple(r["schedule"]) in done:
            continue
        imgs, pq, hit = sample_classes(sampler, r["schedule"], 1000, seed=999, Q=Q, E=E)
        full.append({"schedule": r["schedule"], "nfe": r["nfe"], "p_reward": float(pq.mean()),
                     "acc_eval": float(hit.mean()), **metrics(imgs, "sel5"), **metrics(imgs, "all10")})
        print("FULL", full[-1], flush=True)
        json.dump(full, open(full_path, "w"), indent=2)
        if r["schedule"] in ([10], [2, 4, 4], [4, 4, 2], [1] * 10):
            torchvision.utils.save_image(imgs[::100][:50].float() / 255, OUT / f"fixed_{kind}_{'-'.join(map(str, r['schedule']))}.png", nrow=10)


@torch.no_grad()
def ode_endpoint(net, x, sigma_from, lab, n=8):
    """Heun solve of the PF-ODE from σ_from to 0 (EDM's sampler): the clean image an ideal CTM returns as G(x_t, t, 0)."""
    s = edm_sigmas(n, sigma_max=sigma_from)
    s = s.flip(0)  # noisy -> clean, ends at 0
    for i in range(n):
        sc, sn = s[i], s[i + 1]
        d = (x - net(x, sc.expand(len(x)), lab).float()) / sc
        xn = x + (sn - sc) * d
        if sn > 0:
            d2 = (xn - net(xn, sn.expand(len(x)), lab).float()) / sn
            xn = x + (sn - sc) * 0.5 * (d + d2)
        x = xn
    return x


def _reliability_rows(P, lab):
    final = P[-1]
    rows = []
    for k in range(P.shape[0]):
        agree = float((P[k].argmax(-1) == final.argmax(-1)).float().mean())
        pk_, pf = P[k] - P[k].mean(0), final - final.mean(0)
        corr = (pk_ * pf).sum(0) / (pk_.norm(dim=0) * pf.norm(dim=0) + 1e-8)
        # how well the intermediate target-class score predicts the final one (what the dense reward uses)
        tk, tf = P[k][torch.arange(len(lab)), lab], final[torch.arange(len(lab)), lab]
        tcorr = float(torch.corrcoef(torch.stack([tk, tf]))[0, 1])
        rows.append({"step": k, "agreement": agree, "corr": float(corr.mean()), "target_corr": tcorr})
    return rows


@torch.no_grad()
def reliability():
    """Along 10-step paths, how well does Q of the clean estimate at step k predict Q of the final image?

    Two clean estimates at each state: EDM's x̂₀ = D(x_t, σ_t) (posterior mean, what our dense reward uses), and
    the ODE end point from x_t (what a CTM's G(x_t, t, 0) approximates)."""
    set_seed(0)
    Q = RewardClassifier()
    res = {}
    for kind in ["cond", "uncond"]:
        sampler = EDMSampler(load_edm(kind), edm_sigmas())
        g = torch.Generator(device=DEVICE).manual_seed(11)
        P, Pode, labs = [], [], []
        for b in range(2):
            B = 500
            lab = SEL[torch.arange(B, device=DEVICE) % NUM_TASKS]
            sampler.set_labels(lab)
            oh = torch.nn.functional.one_hot(lab, 10).float() if sampler.cond else None
            x, idx = sampler.init_noise(B, g)
            pk, pode, sig = [], [], []
            for k in range(T_STEPS + 1):
                x0, _, _, _ = sampler.features(x, idx)
                pk.append(Q.probs(x0))
                sk = float(sampler.sigmas[idx[0]])
                sig.append(sk)
                pode.append(Q.probs(ode_endpoint(sampler.net, x, sk, oh)) if sk > 0 else pk[-1])
                if k == T_STEPS:
                    break
                x, idx = sampler.step(x, idx, x0, None, torch.zeros(B, device=DEVICE),
                                      torch.ones(B, device=DEVICE, dtype=torch.long))
            P.append(torch.stack(pk)); Pode.append(torch.stack(pode))
            labs.append(lab)
        P, Pode, lab = torch.cat(P, 1), torch.cat(Pode, 1), torch.cat(labs)
        rows = _reliability_rows(P, lab)
        rows_ode = _reliability_rows(torch.cat([Pode[:-1], P[-1:]]), lab)
        for r, ro, s in zip(rows, rows_ode, sig):
            r["sigma"] = s
            r.update({f"ode_{k}": v for k, v in ro.items() if k != "step"})
            print(kind, r, flush=True)
        res[kind] = rows
    json.dump(res, open(OUT / "reward_reliability_edm.json", "w"), indent=2)

    old = json.load(open(ROOT / "results" / "reward_reliability.json"))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    s = [r["sigma"] for r in res["cond"][:-1]]
    ax.plot(s, [r["ode_agreement"] for r in res["cond"][:-1]], "D-", label="ODE end point (ideal CTM x̂₀), EDM cond.")
    for rows, lab, st in [(old, "small ε-U-Net (first testbed)", "o--"), (res["uncond"], "EDM unconditional", "s-"),
                          (res["cond"], "EDM conditional", "^-")]:
        s = [r["sigma"] for r in rows[:-1]]
        ax.plot(s, [r["agreement"] for r in rows[:-1]], st, label=lab)
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel("noise level σ at which x̂₀ is scored (sampling goes →)")
    ax.set_ylabel("class of x̂₀ = class of final image")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "fig_reliability_edm.png", dpi=170)


@torch.no_grad()
def trajectory():
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    g = torch.Generator(device=DEVICE).manual_seed(3)
    B = 5
    lab = SEL[torch.arange(B, device=DEVICE)]
    sampler.set_labels(lab)
    x, idx = sampler.init_noise(B, g)
    cols, sig = [], []
    for dt in [2, 4, 4, 0]:
        x0, _, _, _ = sampler.features(x, idx)
        cols += [x, x0]
        sig.append(float(sampler.sigmas[idx[0]]))
        if dt == 0:
            break
        x, idx = sampler.step(x, idx, x0, None, torch.zeros(B, device=DEVICE), torch.full((B,), dt, device=DEVICE, dtype=torch.long))
    cols = cols[:-1]  # at σ = 0, x̂₀ = x
    grid = torch.stack(cols, 1).reshape(-1, 3, 32, 32)
    grid = torchvision.utils.make_grid((grid.clamp(-1, 1) + 1) / 2, nrow=len(cols), padding=2, pad_value=1)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.imshow(grid.permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
    labels = []
    for k, s in enumerate(sig):
        labels += [f"x\nσ={s:.3g}"] + ([] if k == len(sig) - 1 else ["x̂₀\n"])
    ax.set_xticks([(i + 0.5) * 34 for i in range(len(cols))])
    ax.set_xticklabels(labels, fontsize=9)
    ax.tick_params(length=0); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("EDM, conditional: noise index 10 → 8 → 4 → 0 (Δt = 2, 4, 4)", fontsize=11, loc="left")
    plt.tight_layout()
    plt.savefig(OUT / "fig_trajectory_edm.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    {"schedules": schedules, "reliability": reliability, "trajectory": trajectory}[sys.argv[1]]()
