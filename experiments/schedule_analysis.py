"""RQ3 fairness check: learned (eta=0) schedules vs *every* fixed 2- and 3-step schedule from the same Δt set.

Writes results/fixed_schedules.json and results/learned_schedules.json.
"""
import itertools
import json
from collections import Counter
from pathlib import Path

import torch

from common import (DEVICE, DT_CHOICES, NUM_TASKS, T_STEPS, EvalClassifier, NavigatorPolicy, RewardClassifier,
                    Sampler, karras_sigmas, load_base_model, set_seed, to_uint8)
from eval_fid import metrics
from train_rl import DT_T, SEL, policy_act

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def fixed_schedules():
    seqs = [s for n in (2, 3) for s in itertools.product(DT_CHOICES, repeat=n) if sum(s) == T_STEPS]
    return sorted(set(seqs), key=lambda s: (len(s), s))


@torch.no_grad()
def main():
    set_seed(0)
    model = load_base_model(RES / "base_unet32_eps_25k.pt")
    sampler = Sampler(model, karras_sigmas(T_STEPS))
    E = EvalClassifier()
    rows = []
    for seq in fixed_schedules():
        g = torch.Generator(device=DEVICE).manual_seed(7)
        imgs, acc = [], []
        for c in range(NUM_TASKS):  # 1000 per target class: accuracy here = how often the unconditional sample is that class
            for _ in range(4):
                x, _ = sampler.sample_fixed(250, list(seq), generator=g)
                imgs.append(to_uint8(x).cpu())
                acc.append((E.probs(x).argmax(-1) == SEL[c]).float().mean().item())
        r = {"schedule": list(seq), "nfe": len(seq), "acc_eval": sum(acc) / len(acc),
             **metrics(torch.cat(imgs), "all10")}
        print(r, flush=True)
        rows.append(r)
    json.dump(rows, open(RES / "fixed_schedules.json", "w"), indent=2)

    # which schedules did the eta=0 schedule-only policies learn?
    Q = RewardClassifier()
    learned = {}
    for run in ["A_T_eta0_s0", "A_D_eta0_s0"]:
        pol = NavigatorPolicy(dt_classes=len(DT_CHOICES), num_tasks=NUM_TASKS).to(DEVICE).eval()
        pol.load_state_dict(torch.load(RES / "runs" / run / "policy.pt", map_location=DEVICE)["policy"])
        cnt = {c: Counter() for c in range(NUM_TASKS)}
        g = torch.Generator(device=DEVICE).manual_seed(999)
        for c in range(NUM_TASKS):
            for _ in range(4):
                task = torch.full((250,), c, device=DEVICE, dtype=torch.long)
                x, idx = sampler.init_noise(250, g)
                seqs = [[] for _ in range(250)]
                for _k in range(10):
                    x0, eps, bott, te = sampler.features(x, idx)
                    om, dti, _ = policy_act(pol, bott, te, task, control_dt=1, control_omega=0)
                    active = idx > 0
                    for i in torch.nonzero(active)[:, 0].tolist():
                        seqs[i].append(int(DT_T[dti[i]]))
                    xn, idn = sampler.step(x, idx, x0, eps, om, DT_T[dti])
                    x = torch.where(active.view(-1, 1, 1, 1), xn, x)
                    idx = torch.where(active, idn, idx)
                    if not active.any():
                        break
                cnt[c].update(tuple(s) for s in seqs)
        total = sum(cnt.values(), Counter())
        learned[run] = {"overall_top5": [[list(k), v / 5000] for k, v in total.most_common(5)],
                        "per_class_top": {str(c): [list(cnt[c].most_common(1)[0][0]), cnt[c].most_common(1)[0][1] / 1000]
                                          for c in range(NUM_TASKS)},
                        "distinct_schedules": len(total)}
        print(run, json.dumps(learned[run]), flush=True)
    json.dump(learned, open(RES / "learned_schedules.json", "w"), indent=2)


if __name__ == "__main__":
    main()
