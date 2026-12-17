"""Fixed schedules scored with the classifiers swapped (ViT = reward, ResNet-18 = judge), for the ES_* runs.

The 42 re-measured schedules of schedules_full_cond.json, 1,000 per class on the final-eval noise (seed 999).

  CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/edm_swap_baselines.py
Writes results_edm/swap_baselines.json (resumable)
"""
import json
from pathlib import Path

from common import EvalClassifier, RewardClassifier
from edm_analysis import sample_classes
from edm_backend import EDMSampler, edm_sigmas, load_edm

RES = Path(__file__).resolve().parent.parent / "results_edm"


def main():
    path = RES / "swap_baselines.json"
    res = json.load(open(path)) if path.exists() else {}
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    Q, E = EvalClassifier(), RewardClassifier()
    for r in json.load(open(RES / "schedules_full_cond.json")):
        key = "-".join(map(str, r["schedule"]))
        if key in res:
            continue
        _, pq, hit = sample_classes(sampler, r["schedule"], 1000, seed=999, Q=Q, E=E)
        res[key] = {"schedule": r["schedule"], "nfe": r["nfe"], "p_reward": float(pq.mean()),
                    "acc_eval": float(hit.mean())}
        print(res[key], flush=True)
        json.dump(res, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
