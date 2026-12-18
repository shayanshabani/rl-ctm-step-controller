"""Reference points without training, for the step 3 table.

  python experiments/reference_baselines.py run       # all rows; finished rows are skipped
  python experiments/reference_baselines.py table     # results_ctm/baselines_extra/references.md

best_of_N   The original unconditional CTM draws N images per slot; the reward classifier keeps the one it scores
            highest. No training, but N times the sampling cost plus N classifier calls per image. Two samplers:
            1 jump (CTM's best single call), and the 4-jump γ = 0.5 sampler our fine-tuned models use.
ceiling     The conditional CTM told to draw the 5 target classes (1000 of each): what an unconditional model
            restricted to those classes could at best reach. Scored with the same reward as the unconditional runs.

Every row: 5000 images, the same metrics as train_lora.py (reward, held-out ViT accuracy, class shares, FID-5k,
precision, recall against the 5 target classes).
"""
import argparse
import json
from pathlib import Path

import torch

from common import DEVICE, SELECTED_CLASSES, SELECTED_INDICES, EvalClassifier, RewardClassifier, to_uint8
from ctm_backend import SIGMA_MIN, load_ctm
from train_lora import SEL, Env, score

ROOT = Path(__file__).resolve().parent.parent
N_IMG, BATCH = 5000, 125


@torch.no_grad()
def one_jump(net, lab, gen, cond):
    x = torch.randn(len(lab), 3, 32, 32, device=DEVICE, generator=gen) * 80.0
    t = torch.full((len(lab),), 80.0, device=DEVICE)
    return net(x, t, torch.full_like(t, SIGMA_MIN), lab if cond else None)


@torch.no_grad()
def images(net, sampler, lab, gen, cond):
    """Images of one sampler, and network calls per image."""
    if sampler == "1jump":
        return one_jump(net, lab, gen, cond), 1
    env = Env(net, "cond" if cond else "uncond", 4, 0.5)  # the sampler of train_lora.py, without an adapter
    x = env.noise(len(lab), gen)
    for k in range(env.n_act):
        m = env.mean(x, torch.full((len(lab),), k, device=DEVICE), lab, tuned=False)
        x = m + env.std[k] * torch.randn(x.shape, device=DEVICE, generator=gen)
    return env.clean(x, env.n_act, lab), 4


@torch.no_grad()
def best_of(net, Q, sampler, N, seed, cond=False):
    """N candidates per slot; keep the highest reward. Returns uint8 images and calls per image."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    out = []
    for s in range(0, N_IMG, BATCH):
        lab = SEL[torch.arange(s, s + BATCH, device=DEVICE) % len(SEL)]  # 1000 of each class for the ceiling
        best, best_q = None, None
        for _ in range(N):
            x, calls = images(net, sampler, lab, gen, cond)
            q = Q.probs(x)[:, SEL].sum(-1)  # the unconditional reward: P(any of the 5 classes)
            if best is None:
                best, best_q = x, q
            else:
                better = q > best_q
                best[better], best_q[better] = x[better], q[better]
        out.append(best)
    return torch.cat(out), calls * N


def metrics(x, Q, E):
    lab = SEL[torch.arange(len(x), device=DEVICE) % len(SEL)]
    q, _, _ = score(Q, x, lab, False)
    _, hit, top = score(E, x, lab, False)
    share = torch.bincount(top, minlength=10).float() / len(x)
    d = {"p_reward": float(q.mean()), "acc_eval": float(hit.mean())}
    d.update({f"share_{n}": float(share[c]) for n, c in zip(SELECTED_CLASSES, SELECTED_INDICES)})
    return d


ROWS = [("best_of", "1jump", n) for n in (1, 2, 4, 8, 16)] + [("best_of", "4jump", n) for n in (1, 2, 4, 8)] + \
       [("ceiling", "1jump", 1), ("ceiling", "4jump", 1)]


def run(out):
    import torchvision
    from ctm_baselines import fid_prc
    out.mkdir(parents=True, exist_ok=True)
    path = out / "references.json"
    done = json.load(open(path)) if path.exists() else {}
    Q, E = RewardClassifier(), EvalClassifier()
    nets = {}
    for kind, sampler, n in ROWS:
        key = f"{kind}_{sampler}_N{n}"
        if key in done:
            continue
        cond = kind == "ceiling"
        if cond not in nets:
            nets = {cond: load_ctm("cond" if cond else "uncond")}  # one model in memory at a time
        x, calls = best_of(nets[cond], Q, sampler, n, seed=999, cond=cond)
        u8 = to_uint8(x).cpu()
        d = {"kind": kind, "sampler": sampler, "N": n, "calls_per_image": calls, "reward_calls_per_image": n if n > 1 else 0,
             "n": N_IMG, **metrics(x, Q, E), **fid_prc(u8, "sel5")}
        torchvision.utils.save_image(u8[:100].float() / 255, out / f"samples_{key}.png", nrow=10)
        done[key] = d
        json.dump(done, open(path, "w"), indent=2)
        print(key, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}), flush=True)


def table(out):
    done = json.load(open(out / "references.json"))
    lines = ["# Reference points (no training)", "", "Made by `experiments/reference_baselines.py table`. 5000 images "
             "per row; reward = P(any of the 5 classes); FID, precision and recall against the 5 target classes.", "",
             "| Method | Sampler | N | Network calls / image | Reward calls / image | Reward | Held-out accuracy | "
             "FID-5k | Precision | Recall |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d in done.values():
        name = "best of N" if d["kind"] == "best_of" else "conditional CTM (ceiling)"
        lines.append(f"| {name} | {d['sampler']} | {d['N']} | {d['calls_per_image']} | {d['reward_calls_per_image']} | "
                     f"{d['p_reward']:.3f} | {d['acc_eval']:.3f} | {d['fid']:.1f} | {d['precision']:.3f} | "
                     f"{d['recall']:.3f} |")
    lines.append("")
    lines.append("best_of with N = 1 is the original unconditional CTM. The ceiling row uses no reward model.")
    (out / "references.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "table"])
    ap.add_argument("--out", default=str(ROOT / "results_ctm" / "baselines_extra" / "references"))
    a = ap.parse_args()
    run(Path(a.out)) if a.mode == "run" else table(Path(a.out))
