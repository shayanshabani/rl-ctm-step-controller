"""Fixed-schedule baselines on the finer 37-level grid (run with RLCTM_LEVELS=37).

On 37 levels the controller can produce millions of schedules, so trying them all is no longer possible. Baselines:
  * karras:  EDM's own n-step schedule (evenly spaced level indices, i.e. Karras ρ = 7 spacing)
  * coarse:  the best schedule of the exhaustive 10-level search at each NFE, mapped onto the fine grid (×4)
  * random:  random search with RL's sample budget: 15 random schedules per NFE (2..6) from the controller's own
             step set, 1,000 samples each (75k samples, RL training uses 150 × 512 = 77k trajectories); the best
             per NFE by the reward classifier (what RL optimises; selecting with the judge would leak) is re-scored
Final scores: 1,000 per class on the final-eval noise (seed 999), with FID-5k, like the RL runs.

  RLCTM_LEVELS=37 CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/edm_fine_baselines.py
Writes results_edm/fine_baselines.json (resumable)
"""
import json
import random
from pathlib import Path

from common import DT_CHOICES, T_STEPS
from edm_analysis import sample_classes
from edm_backend import EDMSampler, edm_sigmas, load_edm
from eval_fid import metrics
from common import EvalClassifier, RewardClassifier

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_edm"
assert T_STEPS == 37, "run with RLCTM_LEVELS=37"


def karras(n):
    """n steps with level indices as even as possible (larger steps first, as in the Karras schedule's index use)."""
    q, r = divmod(T_STEPS, n)
    return tuple([q + 1] * r + [q] * (n - r))


def coarse_best():
    rows = json.load(open(RES / "schedules_full_cond.json"))
    out = {}
    for r in rows:
        if r["nfe"] not in out or r["acc_eval"] > out[r["nfe"]]["acc_eval"]:
            out[r["nfe"]] = r
    return {n: tuple([4 * d for d in r["schedule"][:-1]] + [T_STEPS - 4 * sum(r["schedule"][:-1])])
            for n, r in out.items()}


def random_schedule(n, rng):
    """Uniform over step sequences from DT_CHOICES that reach 0 in exactly n calls (last jump clamped at 0)."""
    while True:
        s = [rng.choice(DT_CHOICES) for _ in range(n)]
        if sum(s[:-1]) < T_STEPS <= sum(s):
            return tuple(s[:-1] + [T_STEPS - sum(s[:-1])])


def main():
    path = RES / "fine_baselines.json"
    res = json.load(open(path)) if path.exists() else {"final": {}, "search": {}}
    save = lambda: json.dump(res, open(path, "w"), indent=2)
    sampler = EDMSampler(load_edm("cond"), edm_sigmas())
    Q, E = RewardClassifier(), EvalClassifier()

    def final(tag, seq):
        key = f"{tag}:{'-'.join(map(str, seq))}"
        if key in res["final"]:
            return
        imgs, pq, hit = sample_classes(sampler, seq, 1000, seed=999, Q=Q, E=E)
        res["final"][key] = {"kind": tag, "schedule": list(seq), "nfe": len(seq), "p_reward": float(pq.mean()),
                             "acc_eval": float(hit.mean()), **metrics(imgs, "sel5")}
        print("FINAL", res["final"][key], flush=True)
        save()

    for n in range(1, 9):
        final("karras", karras(n))
    for n, seq in sorted(coarse_best().items()):
        if n <= 8:
            final("coarse", seq)
    rng = random.Random(0)
    for n in range(2, 7):
        cands = []
        for _ in range(5000):  # NFE 2 has only 6 distinct schedules
            s = random_schedule(n, rng)
            if s not in cands:
                cands.append(s)
            if len(cands) == 15:
                break
        for s in cands:
            key = f"{n}:{'-'.join(map(str, s))}"
            if key in res["search"]:
                continue
            _, pq, hit = sample_classes(sampler, s, 200, seed=7, Q=Q, E=E)
            res["search"][key] = {"schedule": list(s), "nfe": n, "p_reward": float(pq.mean()),
                                  "acc_eval": float(hit.mean())}
            print("SEARCH", res["search"][key], flush=True)
            save()
        best = max((r for r in res["search"].values() if r["nfe"] == n), key=lambda r: r["p_reward"])
        final("random", best["schedule"])


if __name__ == "__main__":
    main()
