"""Wall-clock cost of the reward model next to the CTM (the proposal promised runtime, not only network calls).

  python experiments/time_costs.py --out results_ctm/frontier      # writes timing.json and timing.md

Run it while nothing else uses the GPU. Every number is the median of --reps repetitions after a warm-up, batch 125:
  * one CTM call and one reward-model call;
  * generating with a fine-tuned 4-jump model, and best-of-N with 1 jump (N CTM calls + N reward calls);
  * collecting training paths with the terminal reward, the dense reward and CoCA (estimates, but one reward call).
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from common import DEVICE, RewardClassifier
from ctm_backend import load_ctm
from ctm_lora import add_lora
from train_lora import Env, rollout

ROOT = Path(__file__).resolve().parent.parent
BATCH = 125


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def seconds(fn, reps):
    """Median seconds per 1,000 images."""
    fn(); fn()  # warm-up
    t = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter()
        fn()
        sync(); t.append(time.perf_counter() - t0)
    return statistics.median(t) * 1000 / BATCH


@torch.no_grad()
def main(a):
    net = load_ctm("uncond", use_fp16=True)
    add_lora(net, 8)
    env = Env(net, "uncond", 4, 0.5)
    Q = RewardClassifier()
    lab = env.labels(BATCH)
    img = env.clean(env.noise(BATCH), 0, lab)

    def four_jumps():
        x = env.noise(BATCH)
        for k in range(env.n_act):
            m = env.mean(x, torch.full((BATCH,), k, device=DEVICE), lab)
            x = m + env.std[k] * torch.randn_like(m)
        return env.clean(x, env.n_act, lab)

    def best_of(n):
        for _ in range(n):
            Q.probs(env.clean(env.noise(BATCH), 0, lab))

    jobs = [("one CTM call", 1, 0, lambda: env.clean(env.noise(BATCH), 0, lab)),
            ("one reward-model call", 0, 1, lambda: Q.probs(img)),
            ("sampling: 4 jumps (every fine-tuned model)", 4, 0, four_jumps),
            ("sampling: best of 4, 1 jump", 4, 4, lambda: best_of(4)),
            ("sampling: best of 8, 1 jump", 8, 8, lambda: best_of(8)),
            ("training paths: terminal", 4, 1, lambda: rollout(env, Q, BATCH)),
            ("training paths: dense", 7, 4, lambda: rollout(env, Q, BATCH, env.clean)),
            ("training paths: CoCA", 7, 1, lambda: rollout(env, Q, BATCH, env.clean, score_states=False))]
    rows = []
    for name, ctm, rew, fn in jobs:
        rows.append({"what": name, "ctm_calls": ctm, "reward_calls": rew, "secs_per_1000": seconds(fn, a.reps)})
        print(f"{name}: {rows[-1]['secs_per_1000']:.3f} s per 1,000 images", flush=True)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else DEVICE
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"gpu": gpu, "batch": BATCH, "reps": a.reps, "rows": rows}, open(out / "timing.json", "w"), indent=2)
    lines = ["# Wall-clock cost of the reward model", "",
             f"Made by `experiments/time_costs.py` on {gpu}: median of {a.reps} repetitions, batch {BATCH}, half-precision "
             "CTM. PPO updates are not included.", "",
             "| What | CTM calls per image | Reward calls per image | Seconds per 1,000 images |", "|---|---|---|---|"]
    lines += [f"| {r['what']} | {r['ctm_calls']} | {r['reward_calls']} | {r['secs_per_1000']:.2f} |" for r in rows]
    (out / "timing.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results_ctm" / "frontier"))
    ap.add_argument("--reps", type=int, default=20)
    main(ap.parse_args())
