"""How much could an adaptive schedule gain at all? (no RL)

At each NFE, compare on fresh noise:
  * global:  the one schedule that is best over all classes
  * class:   the best schedule for each class separately (what a class-aware controller could do at best)
  * image:   the fraction of images that at least one schedule of that NFE gets right (a loose upper bound for a
             per-image controller: it also counts lucky hits)
Schedules are chosen on one noise set (A) and scored on another (B), so the class oracle is not inflated by noise.
Every schedule sees the same starting noise, which is what makes the per-image bound meaningful.

  CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/edm_headroom.py
Writes results_edm/headroom_hits.pt (per-sample hits, resumable) and results_edm/headroom.json
"""
import json
from pathlib import Path

import torch

from common import DEVICE, NUM_TASKS, SELECTED_CLASSES, SELECTED_INDICES, EvalClassifier, RewardClassifier
from edm_backend import EDMSampler, edm_sigmas, load_edm

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_edm"
SEL = torch.tensor(SELECTED_INDICES, device=DEVICE)
SETS = {"A": (100, 200), "B": (200, 500)}  # name: (seed, samples per class)
MAX_NFE = 6


def candidates():
    """Every schedule with NFE <= 4, and the 12 best of the screen at NFE 5 and 6."""
    rows = json.load(open(RES / "schedules_screen_cond.json"))
    out = [tuple(r["schedule"]) for r in rows if r["nfe"] <= 4]
    for n in (5, 6):
        out += [tuple(r["schedule"]) for r in sorted([r for r in rows if r["nfe"] == n], key=lambda r: -r["acc_eval"])[:12]]
    return out


@torch.no_grad()
def hits(sampler, Q, E, seq, seed, n):
    """Judge hit and reward P(target) per sample; class c always starts from the same noise (seed + c)."""
    h, p = [], []
    for c in range(NUM_TASKS):
        for b0 in range(0, n, 250):
            B = min(250, n - b0)
            lab = SEL[torch.full((B,), c, device=DEVICE, dtype=torch.long)]
            sampler.set_labels(lab)
            g = torch.Generator(device=DEVICE).manual_seed(seed * 1000 + c * 10 + b0 // 250)
            x, _ = sampler.sample_fixed(B, list(seq), generator=g)
            h.append((E.probs(x).argmax(-1) == lab).cpu())
            p.append(Q.probs(x)[torch.arange(B), lab].cpu())
    return torch.cat(h), torch.cat(p)


def analyse(store):
    task = {k: torch.arange(NUM_TASKS).repeat_interleave(n) for k, (_, n) in SETS.items()}
    out = {}
    for nfe in range(1, MAX_NFE + 1):
        seqs = [s for s in store if len(s) == nfe]
        if not seqs:
            continue
        HA = torch.stack([store[s]["A"][0] for s in seqs]).float()  # (schedules, samples)
        HB = torch.stack([store[s]["B"][0] for s in seqs]).float()
        PA = torch.stack([store[s]["A"][1] for s in seqs])
        g = int(HA.mean(1).argmax())
        per_class, per_class_r = [], []
        cls = {}
        for c in range(NUM_TASKS):
            ma, mb = task["A"] == c, task["B"] == c
            k = int(HA[:, ma].mean(1).argmax())  # by the judge: the best any class-aware controller could do
            kr = int(PA[:, ma].mean(1).argmax())  # by the reward: what a reward-driven controller can find
            per_class.append(float(HB[k, mb].mean()))
            per_class_r.append(float(HB[kr, mb].mean()))
            cls[SELECTED_CLASSES[c]] = {"schedule": list(seqs[k]), "acc_B": per_class[-1],
                                        "global_acc_B": float(HB[g, mb].mean())}
        out[nfe] = {"n_schedules": len(seqs), "global_schedule": list(seqs[g]), "global_acc_B": float(HB[g].mean()),
                    "class_oracle_acc_B": sum(per_class) / NUM_TASKS,
                    "class_by_reward_acc_B": sum(per_class_r) / NUM_TASKS,
                    "image_oracle_acc_B": float(HB.max(0).values.mean()),
                    "per_class": cls}
        print(nfe, {k: v for k, v in out[nfe].items() if k != "per_class"}, flush=True)
    # learned controllers, per class, for comparison (their own final-eval noise)
    learned = {}
    for p in sorted((RES / "runs").glob("EA_*_s*/final_eval.json")):
        f = json.load(open(p))
        learned[p.parent.name] = {"nfe": f["nfe"], "acc": f["acc_eval"],
                                  "per_class": {c: [f[f"nfe_{c}"], f[f"acc_eval_{c}"]] for c in SELECTED_CLASSES}}
    json.dump({"sets": SETS, "by_nfe": out, "learned": learned}, open(RES / "headroom.json", "w"), indent=2)


def main():
    path = RES / "headroom_hits.pt"
    store = torch.load(path) if path.exists() else {}
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    Q, E = RewardClassifier(), EvalClassifier()
    for i, seq in enumerate(candidates()):
        if seq in store:
            continue
        store[seq] = {k: hits(sampler, Q, E, seq, seed, n) for k, (seed, n) in SETS.items()}
        print(i, seq, {k: round(float(v[0].float().mean()), 3) for k, v in store[seq].items()}, flush=True)
        torch.save(store, path)
    analyse(store)


if __name__ == "__main__":
    main()
