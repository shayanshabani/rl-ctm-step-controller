"""Baseline: fine-tuning by reward gradients instead of RL (ReFL, Xu et al. 2023; DRaFT, Clark et al. 2024).

  python experiments/train_refl.py train --name refl --lr 1e-4 --seed 0
  python experiments/train_lora.py table --out <folder>      # same output files as train_lora.py, same table

The same 4-jump γ-sampler, LoRA adapter and evaluation as train_lora.py. Instead of a policy gradient, the reward
classifier's gradient flows back through the final jump (original CTM) and all random jumps (x_{k+1} = mean + std · ε,
reparameterised), and the loss is -Q(final image). This needs a differentiable reward, which ours is; RL does not.
FewStepRL (arXiv 2611.08240) found such trainers the strongest for few-step models with a differentiable reward.

The network runs in full precision here: half-precision gradients overflowed at the low-noise jump in our step 3 tests
(loss scale 4096), and this baseline has no PPO-style safeguard against that. Calls are counted as in train_lora.py (forward calls per image).
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from common import DEVICE, EvalClassifier, RewardClassifier, set_seed
from ctm_backend import load_ctm
from ctm_lora import adapter, add_lora, load_lora, lora_state
from train_lora import SEL, Env, evaluate, snapshot

ROOT = Path(__file__).resolve().parent.parent


def q_grad(Q, x):
    """The reward Q = P(any of the 5 classes) with gradients (RewardClassifier.probs has none)."""
    x = (x.clamp(-1, 1) + 1) / 2
    x = F.interpolate(x, size=Q.size, mode="bilinear", align_corners=False)
    return Q.net((x - Q.mean) / Q.std).softmax(-1)[:, SEL].sum(-1)


def path(env, n, prox):
    """One batch of differentiable paths. Returns Q-ready final images and the mean KL of each jump to the original."""
    lab = env.labels(n)
    x = env.noise(n)
    kl = torch.zeros((), device=DEVICE)
    for k in range(env.n_act):
        kk = torch.full((n,), k, device=DEVICE)
        m = env.mean(x, kk, lab)
        with torch.no_grad():  # only measured (and in the loss with --prox): not training cost
            calls = env.calls
            m0 = env.mean(x, kk, lab, tuned=False)
            env.calls = calls
        kl = kl + 0.5 * (((m - m0) / env.std[k]) ** 2).sum((1, 2, 3)).mean() / env.n_act
        x = m + env.std[k] * torch.randn_like(m)
    return env.clean(x, env.n_act, lab), kl


def train(a):
    out = Path(a.out) / f"{a.name}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.json").exists():
        print(f"{out.name}: already done")
        return
    cfg = vars(a)
    if (out / "config.json").exists():
        old = json.load(open(out / "config.json"))
        diff = [k for k in cfg if k not in ("mode", "out", "epochs", "save_every", "snap_every") and old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f"{out} holds a run with other settings ({', '.join(diff)}). Use another --name.")
    json.dump(cfg, open(out / "config.json", "w"), indent=2)

    set_seed(a.seed)
    net = load_ctm("uncond", use_fp16=False)
    params = add_lora(net, a.rank)
    env = Env(net, "uncond", a.jumps, a.gamma)
    Q, E = RewardClassifier(), EvalClassifier()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    start, log, secs = 0, [], 0.0
    ck_path = out / "checkpoint.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)  # written by this script
        load_lora(net, ck["lora"])
        opt.load_state_dict(ck["opt"])
        start, log, secs, env.calls = ck["epoch"], ck["log"], ck["secs"], ck["calls"]
        torch.set_rng_state(ck["rng"])
        if DEVICE == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"])
        print(f"{out.name}: resuming after epoch {start}", flush=True)

    def save(epoch):
        ck = {"lora": lora_state(net), "opt": opt.state_dict(), "epoch": epoch, "log": log, "secs": secs,
              "calls": env.calls, "rng": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state() if DEVICE == "cuda" else None}
        torch.save(ck, out / "checkpoint.tmp")
        (out / "checkpoint.tmp").replace(ck_path)
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)

    def monitor(epoch):
        d, _ = evaluate(env, Q, E, a.eval_n, 125, seed=1234)  # batch 125, as train_lora.py: the same noise
        print(f"{out.name} epoch {epoch}: reward {d['p_reward']:.3f}, held-out {d['acc_eval']:.3f}", flush=True)
        return {f"eval_{k}": v for k, v in d.items()}

    if start == 0 and a.epochs > 0:
        log.append({"epoch": 0, "calls": 0, "secs": 0.0, **monitor(0)})
    for ep in range(start + 1, a.epochs + 1):
        t0 = time.time()
        rew, kls = [], []
        for _ in range(a.traj // a.batch):  # same number of images per epoch as train_lora.py
            final, kl = path(env, a.batch, a.prox)
            q = q_grad(Q, final)
            loss = -q.mean() + a.prox * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            rew.append(float(q.mean())); kls.append(float(kl))
        if not all(bool(torch.isfinite(p).all()) for p in params):
            raise SystemExit(f"{out.name}: weights are not finite after epoch {ep}; try a smaller --lr")
        secs += time.time() - t0
        row = {"epoch": ep, "calls": env.calls, "secs": secs, "train_reward": sum(rew) / len(rew),
               "kl_ref": sum(kls) / len(kls)}
        if ep % a.eval_every == 0 or ep == a.epochs:
            row.update(monitor(ep))
        log.append(row)
        if a.snap_every and ep % a.snap_every == 0:
            snapshot(net, out, ep, env.calls, secs)
        if ep % a.save_every == 0 or ep == a.epochs:
            save(ep)

    import torchvision
    from ctm_baselines import fid_prc
    d, u8 = evaluate(env, Q, E, a.final_n, 125, seed=999)  # the same noise as train_lora.py's final evaluation
    d.update(n=a.final_n, **fid_prc(u8, "sel5"), train_calls=env.calls, train_secs=secs)
    torch.save(lora_state(net), out / "lora.pt")
    torchvision.utils.save_image(u8[:100].float() / 255, out / "samples.png", nrow=10)
    json.dump(d, open(out / "final.json", "w"), indent=2)
    ck_path.unlink(missing_ok=True)
    print(f"{out.name} FINAL {json.dumps({k: round(v, 4) for k, v in d.items()})}", flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train"])
    ap.add_argument("--name", default="refl")
    ap.add_argument("--out", default=str(ROOT / "results_ctm" / "baselines_extra" / "refl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jumps", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--prox", type=float, default=0.0, help="weight of the KL to the original CTM")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--traj", type=int, default=500, help="images per epoch")
    ap.add_argument("--batch", type=int, default=25,
                    help="images per gradient step (a multiple of 5); every activation of 4 network calls is kept")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_n", type=int, default=500)
    ap.add_argument("--final_n", type=int, default=5000)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--snap_every", type=int, default=0, help="keep the adapter every N epochs in snaps/ (0: never)")
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    if any(v % 5 for v in (args.traj, args.batch)) or args.traj % args.batch or args.eval_n % 125 or args.final_n % 125:
        raise SystemExit("traj and batch must be multiples of 5, traj a multiple of batch, eval_n and final_n of 125")
    train(args)
