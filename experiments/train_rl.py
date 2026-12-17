"""RL sampling-controller experiment (CIFAR-10, 5 target classes).

Reward (our proposal, Eq. 1):  r_k = Q(x0_hat_{k+1}) - Q(x0_hat_k) - eta     (dense)
Final-only counterpart:        r_k = [k is last] * Q(x0_final)    - eta     (terminal)
With gamma = 1 both have the same return up to the action-independent Q(x0_hat_0),
so they define the same optimal policy; any difference is credit assignment / variance.

Usage:
  python experiments/train_rl.py --name AS_D --control_dt 1 --control_omega 1 --reward dense
  python experiments/train_rl.py --backend edm_cond --out results_edm/runs --name EA_D --control_omega 0 ...

With --backend edm_*, the generator is the pretrained EDM network (edm_backend.py), the class label is the
target class (conditional model), and the second action is CTM's stochasticity γ instead of the steering ω.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import (DEVICE, DT_CHOICES, NUM_TASKS, SELECTED_CLASSES, SELECTED_INDICES, T_STEPS,
                    EvalClassifier, NavigatorPolicy, RewardClassifier, Sampler, ValueNet,
                    karras_sigmas, load_base_model, set_seed)

MAX_STEPS = T_STEPS  # enough for the smallest step everywhere
DT_FIXED = 4
SEL = torch.tensor(SELECTED_INDICES, device=DEVICE)
DT_T = torch.tensor(DT_CHOICES, device=DEVICE)


def policy_act(policy, bott, te, task, control_dt, control_omega, greedy=False):
    mean_logit, dt_logits = policy(bott, te, task)
    B = bott.shape[0]
    logp = torch.zeros(B, device=DEVICE)
    if control_omega:
        std = policy.omega_log_std.exp()
        z = mean_logit if greedy else mean_logit + std * torch.randn_like(mean_logit)
        omega = torch.sigmoid(z)
        logp_z = -0.5 * (((z - mean_logit) / std) ** 2 + 2 * policy.omega_log_std + math.log(2 * math.pi))
        logp = logp + logp_z - torch.log(omega * (1 - omega) + 1e-8)
    else:
        omega = torch.zeros(B, device=DEVICE)
    if control_dt:
        dist = torch.distributions.Categorical(logits=dt_logits)
        dt_idx = dt_logits.argmax(-1) if greedy else dist.sample()
        logp = logp + dist.log_prob(dt_idx)
    else:
        dt_idx = torch.full((B,), DT_CHOICES.index(DT_FIXED), device=DEVICE, dtype=torch.long)
    return omega, dt_idx, logp


def policy_logp_entropy(policy, bott, te, task, omega, dt_idx, control_dt, control_omega):
    mean_logit, dt_logits = policy(bott, te, task)
    logp = torch.zeros(bott.shape[0], device=DEVICE)
    ent = torch.zeros((), device=DEVICE)
    if control_omega:
        std = policy.omega_log_std.exp()
        om = omega.clamp(1e-6, 1 - 1e-6)
        z = torch.log(om) - torch.log(1 - om)
        logp_z = -0.5 * (((z - mean_logit) / std) ** 2 + 2 * policy.omega_log_std + math.log(2 * math.pi))
        logp = logp + logp_z - torch.log(om * (1 - om) + 1e-8)
    if control_dt:
        dist = torch.distributions.Categorical(logits=dt_logits)
        logp = logp + dist.log_prob(dt_idx)
        ent = dist.entropy().mean()
    return logp, ent


def reward_image(sampler, x, idx, x0, cfg):
    """The image the reward scores at a state: x̂₀, or with --lookahead k the end of k Euler jumps to σ = 0 (a cheap
    stand-in for the ODE end point a CTM returns in one call; k - 1 extra network calls, not counted in NFE)."""
    k = getattr(cfg, "lookahead", 1)
    return x0 if k <= 1 else sampler.lookahead(x, idx, x0, k)


@torch.no_grad()
def rollout(sampler, Q, policy, value_net, task, cfg, greedy=False, generator=None):
    """One batch of trajectories. Returns per-step tensors (T,B) and final info."""
    B = task.shape[0]
    target = SEL[task]
    if hasattr(sampler, "set_labels"):
        sampler.set_labels(target)
    x, idx = sampler.init_noise(B, generator)
    x0, eps, bott, te = sampler.features(x, idx)
    p_prev = Q.probs(reward_image(sampler, x, idx, x0, cfg))[torch.arange(B), target]
    p_start = p_prev.clone()
    done = torch.zeros(B, device=DEVICE)
    buf = {k: [] for k in ["bott", "te", "omega", "dt_idx", "logp", "value", "reward", "valid", "done"]}
    nfe = torch.zeros(B, device=DEVICE)
    for k in range(MAX_STEPS):
        valid = 1.0 - done
        v = value_net(bott, te, task) if value_net is not None else torch.zeros(B, device=DEVICE)
        omega, dt_idx, logp = policy_act(policy, bott, te, task, cfg.control_dt, cfg.control_omega, greedy)
        x_new, idx_new = sampler.step(x, idx, x0, eps, omega, DT_T[dt_idx])
        nfe += valid
        keep = done.view(-1, 1, 1, 1) > 0.5
        x = torch.where(keep, x, x_new)
        idx = torch.where(done > 0.5, idx, idx_new)
        # features of the new state: reused as next step's input, so the dense reward costs
        # only one classifier call per step, not an extra U-Net call
        x0, eps, bott_n, te_n = sampler.features(x, idx)
        p_curr = Q.probs(reward_image(sampler, x, idx, x0, cfg))[torch.arange(B), target]
        just_done = (idx == 0).float() * valid
        if cfg.reward == "dense":
            r = (p_curr - p_prev) * valid
        else:
            r = just_done * p_curr
        r = r - cfg.eta * valid
        for key, val in zip(buf.keys(), [bott, te, omega, dt_idx, logp, v, r, valid, None]):
            if key != "done":
                buf[key].append(val)
        done = torch.maximum(done, (idx == 0).float())
        buf["done"].append(done.clone())
        p_prev = torch.where(valid > 0.5, p_curr, p_prev)
        bott, te = bott_n, te_n
        if (done > 0.5).all():
            break
    out = {k: torch.stack(v, 0) for k, v in buf.items()}
    out.update(x_final=x, p_final=p_prev, p_start=p_start, nfe=nfe, task=task)
    return out


def gae(rewards, values, valid, gamma, lam):
    Tn, B = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, device=DEVICE)
    for t in reversed(range(Tn)):
        next_v = values[t + 1] * valid[t + 1] if t + 1 < Tn else torch.zeros(B, device=DEVICE)
        delta = rewards[t] + gamma * next_v - values[t]
        last = (delta + gamma * lam * (valid[t + 1] if t + 1 < Tn else 0.0) * last) * valid[t]
        adv[t] = last
    return adv, adv + values


def ppo_update(policy, value_net, opt, batches, cfg):
    stats = []
    flat = {}
    for key in ["bott", "te", "omega", "dt_idx", "logp", "adv", "ret", "valid", "task"]:
        parts = []
        for b in batches:
            if key == "task":
                parts.append(b["task"].unsqueeze(0).expand(b["valid"].shape[0], -1).reshape(-1))
            else:
                t = b[key]
                parts.append(t.reshape(t.shape[0] * t.shape[1], *t.shape[2:]))
        flat[key] = torch.cat(parts, 0)
    m = flat["valid"] > 0.5
    flat = {k: v[m] for k, v in flat.items()}
    adv = flat["adv"]
    flat["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = flat["adv"].shape[0]
    policy.train(); value_net.train()
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, cfg.minibatch):
            i = perm[s:s + cfg.minibatch]
            logp, ent = policy_logp_entropy(policy, flat["bott"][i], flat["te"][i], flat["task"][i],
                                            flat["omega"][i], flat["dt_idx"][i], cfg.control_dt, cfg.control_omega)
            ratio = torch.exp(logp - flat["logp"][i])
            a = flat["adv"][i]
            pl = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            vl = F.mse_loss(value_net(flat["bott"][i], flat["te"][i], flat["task"][i]), flat["ret"][i])
            loss = pl + cfg.vf_coef * vl - cfg.ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value_net.parameters()), 1.0)
            opt.step()
            stats.append((pl.item(), vl.item(), ent.item()))
    policy.eval(); value_net.eval()
    s = np.array(stats)
    return s[:, 0].mean(), s[:, 1].mean(), s[:, 2].mean()


@torch.no_grad()
def evaluate(sampler, Q, E, policy, cfg, n_per_class, seed, return_images=False, greedy=False):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    res = {"p_reward": [], "p_eval": [], "acc_eval": [], "nfe": [], "task": [], "dt_first": []}
    imgs = []
    for c in range(NUM_TASKS):
        left = n_per_class
        while left > 0:
            B = min(250, left)
            task = torch.full((B,), c, device=DEVICE, dtype=torch.long)
            out = rollout(sampler, Q, policy, None, task, cfg, greedy=greedy, generator=g)
            pe = E.probs(out["x_final"])
            res["p_reward"].append(out["p_final"])
            res["p_eval"].append(pe[torch.arange(B), SEL[task]])
            res["acc_eval"].append((pe.argmax(-1) == SEL[task]).float())
            res["nfe"].append(out["nfe"])
            res["task"].append(task)
            res["dt_first"].append(DT_T[out["dt_idx"][0]].float())
            if return_images:
                imgs.append(out["x_final"].cpu())
            left -= B
    res = {k: torch.cat(v).cpu() for k, v in res.items()}
    if return_images:
        res["images"] = torch.cat(imgs)
    return res


def summarize(res):
    d = {k: float(res[k].mean()) for k in ["p_reward", "p_eval", "acc_eval", "nfe"]}
    for c, name in enumerate(SELECTED_CLASSES):
        m = res["task"] == c
        d[f"p_reward_{name}"] = float(res["p_reward"][m].mean())
        d[f"acc_eval_{name}"] = float(res["acc_eval"][m].mean())
        d[f"nfe_{name}"] = float(res["nfe"][m].mean())
    return d


class TeacherPolicy(torch.nn.Module):
    """Stand-in 'policy' for the no-RL teacher: fixed dt, omega = 0."""

    def forward(self, bott, te, task):
        B = bott.shape[0]
        return torch.zeros(B, device=DEVICE), torch.zeros(B, len(DT_CHOICES), device=DEVICE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--control_dt", type=int, default=1)
    ap.add_argument("--control_omega", type=int, default=1)
    ap.add_argument("--reward", choices=["dense", "terminal"], default="dense")
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--rollout_traj", type=int, default=512)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--eval_n", type=int, default=100, help="per class, during training")
    ap.add_argument("--final_n", type=int, default=1000, help="per class, final eval")
    ap.add_argument("--base_ckpt", default="results/base_unet32_eps_25k.pt")
    ap.add_argument("--lookahead", type=int, default=1, help="score the end of k Euler jumps instead of x̂₀")
    ap.add_argument("--swap_clf", action="store_true", help="ViT as reward, ResNet-18 as held-out judge")
    ap.add_argument("--backend", choices=["unet", "edm_cond", "edm_uncond"], default="unet")
    ap.add_argument("--out", default="results/runs")
    cfg = ap.parse_args()

    set_seed(cfg.seed)
    out_dir = Path(cfg.out) / f"{cfg.name}_s{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "final_eval.json").exists():
        print(f"[{cfg.name} s{cfg.seed}] already done, skipping")
        return
    # training finished but final eval did not (e.g. the process was killed): evaluate only
    log_path = out_dir / "train_log.csv"
    trained = ((out_dir / "policy.pt").exists() and log_path.exists()
               and int(pd.read_csv(log_path)["epoch"].max()) == cfg.epochs)
    json.dump(vars(cfg), open(out_dir / "config.json", "w"), indent=2)

    if cfg.backend == "unet":
        sampler = Sampler(load_base_model(Path(cfg.base_ckpt)), karras_sigmas(T_STEPS))
        dims = {}
    else:
        from edm_backend import BOTT_CH, TIME_DIM, EDMSampler, edm_sigmas, load_edm
        sampler = EDMSampler(load_edm(cfg.backend.split("_")[1]), edm_sigmas())
        dims = {"bottleneck_ch": BOTT_CH, "time_dim": TIME_DIM}
    Q, E = (EvalClassifier(), RewardClassifier()) if cfg.swap_clf else (RewardClassifier(), EvalClassifier())

    teacher = cfg.epochs == 0
    if teacher:
        cfg.control_dt, cfg.control_omega = 0, 0
        policy = TeacherPolicy()
    else:
        policy = NavigatorPolicy(dt_classes=len(DT_CHOICES), num_tasks=NUM_TASKS, **dims).to(DEVICE).eval()
        value_net = ValueNet(num_tasks=NUM_TASKS, **dims).to(DEVICE).eval()
        opt = torch.optim.AdamW(list(policy.parameters()) + list(value_net.parameters()), lr=cfg.lr,
                                weight_decay=1e-4)

    log = []
    t_start = time.time()
    if trained:
        ck = torch.load(out_dir / "policy.pt", map_location=DEVICE)
        policy.load_state_dict(ck["policy"])
        value_net.load_state_dict(ck["value"])
        print(f"[{cfg.name} s{cfg.seed}] loaded trained policy, running final eval only")
    for ep in range(1, 0 if trained else cfg.epochs + 1):
        batches = []
        for _ in range(math.ceil(cfg.rollout_traj / cfg.batch)):
            task = torch.randint(0, NUM_TASKS, (cfg.batch,), device=DEVICE)
            b = rollout(sampler, Q, policy, value_net, task, cfg)
            b["adv"], b["ret"] = gae(b["reward"], b["value"], b["valid"], cfg.gamma, cfg.lam)
            batches.append(b)
        pl, vl, ent = ppo_update(policy, value_net, opt, batches, cfg)
        row = {"epoch": ep, "train_p_final": float(torch.cat([b["p_final"] for b in batches]).mean()),
               "train_nfe": float(torch.cat([b["nfe"] for b in batches]).mean()),
               "train_return": float(torch.cat([b["reward"].sum(0) for b in batches]).mean()),
               "adv_std_raw": float(torch.cat([b["adv"][b["valid"] > 0.5] for b in batches]).std()),
               "policy_loss": pl, "value_loss": vl, "entropy": ent,
               "omega_mean": float(torch.cat([(b["omega"] * b["valid"]).sum(0) / b["valid"].sum(0) for b in batches]).mean()),
               "elapsed_s": time.time() - t_start}
        if ep % cfg.eval_every == 0 or ep == cfg.epochs:
            row.update({f"eval_{k}": v for k, v in summarize(
                evaluate(sampler, Q, E, policy, cfg, cfg.eval_n, seed=1234)).items()})
            print(f"[{cfg.name} s{cfg.seed}] ep {ep} p_train={row['train_p_final']:.3f} "
                  f"nfe={row['train_nfe']:.2f} eval p_rew={row['eval_p_reward']:.3f} "
                  f"acc_eval={row['eval_acc_eval']:.3f} ({row['elapsed_s']:.0f}s)", flush=True)
        log.append(row)
        if ep % 25 == 0:
            pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)
    if log:
        pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)
        torch.save({"policy": policy.state_dict(), "value": value_net.state_dict()}, out_dir / "policy.pt")

    # final evaluation on held-out seeds (stochastic policy, as it was trained)
    t0 = time.time()
    res = evaluate(sampler, Q, E, policy, cfg, cfg.final_n, seed=999, return_images=True)
    torch.cuda.synchronize()
    wall = time.time() - t0
    final = summarize(res)
    final["eval_wall_s"] = wall
    final["n_samples"] = int(res["images"].shape[0])
    torch.save({"images": res["images"], "task": res["task"]}, out_dir / "final_samples.pt")
    json.dump(final, open(out_dir / "final_eval.json", "w"), indent=2)
    print(f"[{cfg.name} s{cfg.seed}] FINAL", json.dumps({k: round(v, 4) for k, v in final.items()
                                                       if not any(c in k for c in SELECTED_CLASSES)}))


if __name__ == "__main__":
    main()
