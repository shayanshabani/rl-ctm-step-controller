"""Step 3 of the final plan: RL fine-tuning of the pretrained CTM with dense process rewards.

  python experiments/train_lora.py train --name D --reward dense --prox 0 --seed 0
  python experiments/train_lora.py train --name base --epochs 0        # the pretrained CTM, evaluated the same way
  python experiments/train_lora.py table --out results_ctm/lora        # summary.md and curves.png from all runs

Sampling is a fixed schedule of K jumps with CTM's γ-sampling. Jump k is a Gaussian policy (DDPO, Black et al. 2024):

    x_{k+1} ~ N( G_θ(x_k, t_k, s_k), std_k² I ),    s_k < t_{k+1} and std_k from γ.

Only the first K - 1 jumps are random. The last one goes to the clean end and has no noise, so RL cannot train it. It
therefore always uses the original CTM, and so does the clean estimate x̂₀(x_k) = G_0(x_k, t_k, σ_min). LoRA acts on the
random jumps only.

Rewards, with Φ_k = Q(x̂₀(x_k)) and Q from the ResNet-18:
    terminal   0 for every jump but the last random one, which gets Q(final image)
    dense      r_k = Φ_{k+1} - Φ_k                                                        (proposal, Eq. 1)
    dense_blurry   the same, but Φ_k for k < K - 1 scores the blurry denoiser output g_0(x_k, t_k, t_k) instead of x̂₀.
               Step 2 showed that it says nothing about the final image early on, so this tests whether a dense reward
               needs a reliable estimate. Φ_{K-1} is still Q(final image).
    dense_fit  r_k = b_{k+1} Φ_{k+1} - b_k Φ_k, with b_{K-1} = 1 and the other b_k fitted on every batch: the
               least-squares slope of Q(final) on Φ_k (fit_slopes). It trusts each estimate as much as it predicts the
               final reward. b_k = 0 for k < K - 1 gives exactly the terminal advantages, b_k = 1 exactly the dense ones.
    blurry_fit the same with the blurry estimates of dense_blurry: they predict little, so b_k should be near 0.
    coca       baseline: CoCA (arXiv 2505.19196), following its code (github.com/Lil-Shake/CoCA, scripts/train_coca.py
               and pipeline_with_logprob_coca.py, commit cf2ce87). See coca_advantages. The reward model scores only
               the final image; the estimates cost the same network calls as dense.
The final image is x̂₀(x_{K-1}), so Φ_{K-1} = Q(final image), and the dense rewards of a path add up to Q(final) - Φ_0.
Φ_0 does not depend on any action and Φ never changes during training, so all rewards have the same optimal policy
(potential-based shaping). The step cost of Eq. 1 is the same for every path here, because the schedule is fixed.

Advantages: GAE(λ) with the batch mean per jump (and per class) as the value; no critic. With λ = 1, dense is the
terminal reward minus what the model already predicted at that state. With λ = 0 each jump is judged only by its own r_k,
which relies fully on Φ being reliable (RQ1).

Proximity term (--prox c): adds c · KL(π_θ || π_0) to the loss, with π_0 the same jump of the original CTM.

Task (Q, judge, FID reference), the 5 classes of the midterm:
    --kind cond     the target class is the label; Q = P(target class)
    --kind uncond   the model has no label; Q = P(any of the 5 classes), so it must learn to draw only those
"""
import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch

from common import DEVICE, SELECTED_CLASSES, SELECTED_INDICES, EvalClassifier, RewardClassifier, set_seed, to_uint8
from ctm_backend import SIGMA_MIN, ctm_sigmas, load_ctm
from ctm_lora import adapter, add_lora, load_lora, lora_state

ROOT = Path(__file__).resolve().parent.parent
SEL = torch.tensor(SELECTED_INDICES, device=DEVICE)


class Env:
    """The pretrained CTM as an environment: schedule, jumps and clean estimates. Counts network calls per image."""

    def __init__(self, net, kind, jumps, gamma):
        if not 0 < gamma <= 1 or jumps < 2:
            raise ValueError("fine-tuning needs random jumps: use 0 < gamma <= 1 and at least 2 jumps")
        self.net, self.cond = net, kind == "cond"
        self.t = ctm_sigmas(jumps).flip(0)  # t[0] = 80 ... t[jumps] = σ_min
        nxt = self.t[1:-1]
        self.s = math.sqrt(1 - gamma ** 2) * (nxt - SIGMA_MIN) + SIGMA_MIN  # where jump k lands before the new noise
        self.std = (nxt ** 2 - self.s ** 2).sqrt()
        self.n_act = jumps - 1
        self.calls = 0

    def labels(self, n):
        """n labels, equally many of each class. The unconditional model ignores them."""
        return SEL[torch.arange(n, device=DEVICE) % len(SEL)]

    def noise(self, n, gen=None):
        return torch.randn(n, 3, 32, 32, device=DEVICE, generator=gen) * self.t[0]

    def mean(self, x, k, lab, tuned=True):
        """Mean of jump k, for a tensor k with one jump index per image."""
        self.calls += len(x)
        with adapter(self.net, tuned):
            return self.net(x, self.t[k], self.s[k], lab if self.cond else None)

    def clean(self, x, k, lab):
        """x̂₀ of the original CTM at state k; at the last state this is the final image."""
        self.calls += len(x)
        t = self.t[k].expand(len(x))
        with adapter(self.net, False):
            return self.net(x, t, torch.full_like(t, SIGMA_MIN), lab if self.cond else None)

    def blurry(self, x, k, lab):
        """The original CTM's denoiser output at state k: the mean of all images that fit x, as EDM's network gives."""
        self.calls += len(x)
        with adapter(self.net, False):
            return self.net.denoiser(x, self.t[k].expand(len(x)), lab if self.cond else None)


def score(clf, x, lab, cond):
    """Per image: the task score under a classifier, and whether its top class is a correct one."""
    p = clf.probs(x)
    top = p.argmax(-1)
    if cond:
        return p[torch.arange(len(x)), lab], (top == lab).float(), top
    return p[:, SEL].sum(-1), torch.isin(top, SEL).float(), top


@torch.no_grad()
def rollout(env, Q, n, estimate=None, gen=None, tuned=True, score_states=True):
    """n paths. Returns states, actions and means of the random jumps (n_act, n, ...), Φ, and the final images.
    estimate: env.clean or env.blurry, scored at every state for a dense reward; None for a terminal reward, which then
    costs K calls per path instead of 2K - 1. score_states=False keeps the estimates ("est") instead of scoring them."""
    lab = env.labels(n)
    x = env.noise(n, gen)
    X, M, Y, phi, est = [], [], [], [], []
    for k in range(env.n_act):
        if estimate is not None and score_states:
            phi.append(score(Q, estimate(x, k, lab), lab, env.cond)[0])
        elif estimate is not None:
            est.append(estimate(x, k, lab))
        m = env.mean(x, torch.full((n,), k, device=DEVICE), lab, tuned)
        y = m + env.std[k] * torch.randn(x.shape, device=DEVICE, generator=gen)
        X.append(x); M.append(m); Y.append(y)
        x = y
    final = env.clean(x, env.n_act, lab)
    phi.append(score(Q, final, lab, env.cond)[0])
    out = {"x": torch.stack(X), "mean": torch.stack(M), "y": torch.stack(Y), "phi": torch.stack(phi), "lab": lab,
           "final": final}
    if est:
        out["est"] = torch.stack(est)
    return out


def coca_advantages(b, lab, cond, clip=5.0):
    """CoCA's advantages, (n_act, n), as in the authors' code with temporal_alpha = 0 and one step per window:
      1. A = the final reward standardised (per class if cond; the authors: per prompt), clipped to ±5
      2. c_k = cosine similarity of x̂₀ at state k and the final image, c_{K-1} = 1 (the final image itself)
      3. w_k = (c_{k+1} - c_k) / (c_{K-1} - c_0): the share of the total change made by jump k (may be negative)
      4. jump k gets A · Σ_{j >= k} w_j, and these are standardised together, clipped to ±5 in the update
    Their x̂₀ is the DDIM estimate, free in their sampler; ours is CTM's jump estimate, the same as dense uses.
    Not taken over: their running buffer of past rewards per prompt (here: the current batch)."""
    q = b["phi"][-1]
    A = torch.empty_like(q)
    for c in (lab.unique() if cond else [None]):
        m = lab == c if cond else torch.ones_like(lab, dtype=torch.bool)
        A[m] = (q[m] - q[m].mean()) / (q[m].std(unbiased=False) + 1e-6)
    A = A.clamp(-clip, clip)
    sim = torch.nn.functional.cosine_similarity(b["est"].flatten(2), b["final"].flatten(1)[None], dim=-1)
    sim = torch.cat([sim, torch.ones_like(sim[:1])])
    gain = sim[1:] - sim[:-1]
    total = gain.sum(0, keepdim=True)  # = 1 - c_0 >= 0
    w = torch.where(total > 1e-4, gain / total.clamp(min=1e-4), torch.full_like(gain, 1 / gain.shape[0]))
    togo = w.flip(0).cumsum(0).flip(0)
    adv = A * togo
    return ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)).clamp(-clip, clip)


def fit_slopes(phi, lab, cond):
    """b_k for the states of the random jumps, (n_act,): least-squares slope of Q(final) on Φ_k over the batch (around
    the class means if cond). Among all b it gives Q(final) - b Φ_k the smallest variance, so without λ no jump's
    advantage is noisier than with the terminal (b = 0) or the dense reward (b = 1)."""
    phi = phi.double()
    mean = torch.zeros_like(phi)
    for c in (lab.unique() if cond else [None]):
        m = lab == c if cond else torch.ones_like(lab, dtype=torch.bool)
        mean[:, m] = phi[:, m].mean(1, keepdim=True)
    d = phi - mean
    var = (d[:-1] ** 2).mean(1)
    slope = (d[:-1] * d[-1]).mean(1) / var.clamp(min=1e-12)
    return torch.where(var > 1e-8, slope, torch.zeros_like(slope)).float()  # a constant estimate predicts nothing


def step_rewards(b, reward, n_act, slopes=None):
    """Reward of each random jump, (n_act, n). slopes: b_k of fit_slopes, for the fitted rewards."""
    phi = b["phi"]
    if reward in ("dense_fit", "blurry_fit"):
        phi = torch.cat([slopes[:, None] * phi[:-1], phi[-1:]])
        return phi[1:] - phi[:-1]
    if reward in ("dense", "dense_blurry"):
        return phi[1:] - phi[:-1]
    r = torch.zeros(n_act, phi.shape[1], device=phi.device)
    r[-1] = phi[-1]  # terminal
    return r


def advantages(r, lab, cond, lam):
    """GAE(λ) per jump, (n_act, n), from the rewards of step_rewards."""
    n_act = r.shape[0]
    togo = r.flip(0).cumsum(0).flip(0)
    value = torch.zeros(n_act + 1, r.shape[1], device=r.device)  # value after the last random jump is 0
    for c in (lab.unique() if cond else [None]):
        m = lab == c if cond else torch.ones_like(lab, dtype=torch.bool)
        value[:-1, m] = togo[:, m].mean(1, keepdim=True)
    delta = r + value[1:] - value[:-1]
    adv = torch.zeros_like(r)
    run = torch.zeros_like(r[0])
    for k in reversed(range(n_act)):
        run = delta[k] + lam * run
        adv[k] = run
    return adv


def update(env, opt, scaler, params, b, adv, a):
    """PPO on the Gaussian jumps. Returns averages for the log."""
    K, n = adv.shape
    k_all = torch.arange(K, device=DEVICE).repeat_interleave(n)
    lab = b["lab"].repeat(K)
    x, y, m_old = (b[key].flatten(0, 1) for key in ["x", "y", "mean"])
    adv = (adv / (adv.std() + 1e-8)).flatten()
    # the original CTM's means: the proximity term needs them, and every run logs its drift (kl_ref) from them, so the
    # runs with and without the term can be compared. Without the term they only measure, so they are not training cost.
    calls = env.calls
    with torch.no_grad():
        m_ref = torch.cat([env.mean(x[i], k_all[i], lab[i], tuned=False)
                           for i in torch.arange(K * n, device=DEVICE).split(a.roll_batch)])
    if a.prox == 0:
        env.calls = calls
    logs, first_kl, skipped = [], None, 0
    for _ in range(a.ppo_epochs):
        for mb in torch.randperm(K * n, device=DEVICE).split(a.minibatch):
            opt.zero_grad(set_to_none=True)
            stat = torch.zeros(4, device=DEVICE)
            for i in mb.split(a.micro):
                std = env.std[k_all[i]].view(-1, 1, 1, 1)
                m = env.mean(x[i], k_all[i], lab[i])
                z_old, z = (y[i] - m_old[i]) / std, (y[i] - m) / std
                logr = 0.5 * (z_old ** 2 - z ** 2).sum((1, 2, 3))  # log π_new(y) - log π_old(y)
                ratio = logr.clamp(max=20).exp()
                pg = -torch.min(ratio * adv[i], ratio.clamp(1 - a.clip, 1 + a.clip) * adv[i])
                kl_ref = 0.5 * (((m - m_ref[i]) / std) ** 2).sum((1, 2, 3))
                loss = pg + a.prox * kl_ref if a.prox > 0 else pg
                scaler.scale(loss.sum() / len(mb)).backward()
                with torch.no_grad():
                    kl_old = 0.5 * (((m - m_old[i]) / std) ** 2).sum((1, 2, 3))
                    stat += torch.stack([pg.sum(), kl_old.sum(), ((ratio - 1).abs() > a.clip).float().sum(),
                                         kl_ref.sum()]) / len(mb)
            if first_kl is None:
                first_kl = float(stat[1])  # before any update: must be about 0, otherwise old and new means disagree
            if float(stat[1]) > a.max_kl:  # moved too far from the policy that made the data: collect new data
                return {**_mean(logs or [stat]), "kl_start": first_kl, "steps": len(logs) - skipped, "skipped": skipped,
                        "stopped": 1}
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            before = scaler.get_scale()
            scaler.update()
            skipped += scaler.get_scale() < before
            logs.append(stat)
    return {**_mean(logs), "kl_start": first_kl, "steps": len(logs) - skipped, "skipped": skipped,
            "stopped": 0}


def _mean(logs):
    v = torch.stack(logs).mean(0).tolist()
    return dict(zip(["pg_loss", "kl_old", "clip_frac", "kl_ref"], v))


@torch.no_grad()
def evaluate(env, Q, E, n, batch, seed):
    """Fixed noise. Reward classifier, held-out ViT judge, and how the judge's top classes are spread."""
    calls = env.calls
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    imgs, q, hit, top = [], [], [], []
    for s in range(0, n, batch):
        b = rollout(env, Q, min(batch, n - s), gen=gen)
        _, h, c = score(E, b["final"], b["lab"], env.cond)
        imgs.append(to_uint8(b["final"]).cpu()); q.append(b["phi"][-1]); hit.append(h); top.append(c)
    env.calls = calls  # evaluation is not training cost
    share = torch.bincount(torch.cat(top), minlength=10).float() / n
    d = {"p_reward": float(torch.cat(q).mean()), "acc_eval": float(torch.cat(hit).mean())}
    d.update({f"share_{name}": float(share[c]) for name, c in zip(SELECTED_CLASSES, SELECTED_INDICES)})
    return d, torch.cat(imgs)


def snapshot(net, out, epoch, calls, secs):
    """The adapter after this epoch, for experiments/eval_frontier.py (reward and FID along training)."""
    (out / "snaps").mkdir(exist_ok=True)
    torch.save({"lora": lora_state(net), "epoch": epoch, "calls": calls, "secs": secs}, out / "snaps" / f"e{epoch:03d}.pt")


RUNTIME_ONLY = {"mode", "out", "epochs", "roll_batch", "micro", "save_every", "snap_every"}  # may change when a run is resumed


def train(a):
    out = Path(a.out) / f"{a.name}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.json").exists():
        print(f"{out.name}: already done")
        return
    cfg = vars(a)
    if (out / "config.json").exists():
        old = json.load(open(out / "config.json"))
        diff = [k for k in cfg if k not in RUNTIME_ONLY and old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f"{out} holds a run with other settings ({', '.join(diff)}). Use another --name.")
    json.dump(cfg, open(out / "config.json", "w"), indent=2)

    set_seed(a.seed)
    net = load_ctm(a.kind, use_fp16=not a.fp32)
    params = add_lora(net, a.rank)
    env = Env(net, a.kind, a.jumps, a.gamma)
    Q, E = RewardClassifier(), EvalClassifier()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    # Half precision on the GPU needs loss scaling. A step whose gradients overflow is skipped and the scale is halved.
    scaler = torch.amp.GradScaler(DEVICE, init_scale=1024, enabled=DEVICE == "cuda" and not a.fp32)
    start, log, secs = 0, [], 0.0
    ck_path = out / "checkpoint.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)  # written by this script
        load_lora(net, ck["lora"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, log, secs, env.calls = ck["epoch"], ck["log"], ck["secs"], ck["calls"]
        torch.set_rng_state(ck["rng"])
        if DEVICE == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"])
        print(f"{out.name}: resuming after epoch {start}", flush=True)
    else:
        print(f"{out.name}: {sum(p.numel() for p in params) / 1e6:.2f} M trainable parameters", flush=True)

    def save(epoch):
        ck = {"lora": lora_state(net), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "log": log,
              "secs": secs, "calls": env.calls, "rng": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state() if DEVICE == "cuda" else None}
        torch.save(ck, out / "checkpoint.tmp")
        (out / "checkpoint.tmp").replace(ck_path)
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)

    def monitor(epoch):
        d, _ = evaluate(env, Q, E, a.eval_n, a.roll_batch, seed=1234)
        print(f"{out.name} epoch {epoch}: reward {d['p_reward']:.3f}, held-out {d['acc_eval']:.3f}", flush=True)
        return {f"eval_{k}": v for k, v in d.items()}

    estimate = {"terminal": None, "dense": env.clean, "dense_blurry": env.blurry, "coca": env.clean,
                "dense_fit": env.clean, "blurry_fit": env.blurry}[a.reward]
    if start == 0 and a.epochs > 0:
        log.append({"epoch": 0, "calls": 0, "secs": 0.0, **monitor(0)})
    for ep in range(start + 1, a.epochs + 1):
        t0 = time.time()
        parts = [rollout(env, Q, min(a.roll_batch, a.traj - s), estimate, score_states=a.reward != "coca")
                 for s in range(0, a.traj, a.roll_batch)]
        b = {key: torch.cat([p[key] for p in parts], 0 if key in ("lab", "final") else 1) for key in parts[0]}
        slopes = fit_slopes(b["phi"], b["lab"], env.cond) if a.reward.endswith("_fit") else None
        if a.reward == "coca":
            adv = coca_advantages(b, b["lab"], env.cond)
        else:
            adv = advantages(step_rewards(b, a.reward, env.n_act, slopes), b["lab"], env.cond, a.lam)
        stats = update(env, opt, scaler, params, b, adv, a)
        if not all(bool(torch.isfinite(p).all()) for p in params):
            raise SystemExit(f"{out.name}: weights are not finite after epoch {ep}; try a smaller --lr")
        if ep > 3 and stats["steps"] == 0:
            raise SystemExit(f"{out.name}: epoch {ep} made no update ({stats['skipped']} overflows, KL {stats['kl_old']:.2f} "
                             f"to the old policy). Try --fp32, or a smaller --lr.")
        secs += time.time() - t0
        row = {"epoch": ep, "calls": env.calls, "secs": secs, "train_reward": float(b["phi"][-1].mean()),
               "adv_std_raw": float(adv.std()), **{f"adv_std_{k}": float(adv[k].std()) for k in range(env.n_act)}, **stats}
        if slopes is not None:
            row.update({f"fit_{k}": float(v) for k, v in enumerate(slopes)})
        if ep % a.eval_every == 0 or ep == a.epochs:
            row.update(monitor(ep))
        log.append(row)
        if a.snap_every and ep % a.snap_every == 0:
            snapshot(net, out, ep, env.calls, secs)
        if ep % a.save_every == 0 or ep == a.epochs:
            save(ep)

    # final evaluation: images the training never monitored, against the 5 target classes
    import torchvision
    from ctm_baselines import fid_prc
    d, u8 = evaluate(env, Q, E, a.final_n, a.roll_batch, seed=999)
    d.update(n=a.final_n, **fid_prc(u8, "sel5"), train_calls=env.calls, train_secs=secs)
    torch.save(lora_state(net), out / "lora.pt")
    torchvision.utils.save_image(u8[:100].float() / 255, out / "samples.png", nrow=10)
    json.dump(d, open(out / "final.json", "w"), indent=2)
    ck_path.unlink(missing_ok=True)
    print(f"{out.name} FINAL {json.dumps({k: round(v, 4) for k, v in d.items()})}", flush=True)


def table(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(a.out)
    rows, curves = [], {}
    for f in sorted(root.glob("*/final.json")):
        cfg = json.load(open(f.parent / "config.json"))
        row = {"run": cfg["name"], **json.load(open(f))}
        if (f.parent / "train_log.csv").exists():
            L = pd.read_csv(f.parent / "train_log.csv")
            curves.setdefault(cfg["name"], []).append(L)
            row["drift"] = L["kl_ref"].dropna().tail(5).mean()  # KL to the original CTM per jump, last 5 epochs
        rows.append(row)
    if not rows:
        raise SystemExit(f"no finished runs in {root}")
    df = pd.DataFrame(rows)
    df.to_csv(root / "summary.csv", index=False)
    cols = [("p_reward", "Reward", 3), ("acc_eval", "Held-out accuracy", 3), ("fid", "FID-5k", 1),
            ("precision", "Precision", 3), ("recall", "Recall", 3), ("train_calls", "Training calls", 0),
            ("train_secs", "Training seconds", 0), ("drift", "Drift (KL to original)", 2)]
    lines = ["# LoRA fine-tuning", "", "Made by `experiments/train_lora.py table`. Mean ± standard deviation over seeds. "
             "FID, precision and recall against the 5 target classes.", "",
             "| Run | Seeds | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    if "drift" not in df:
        df["drift"] = float("nan")
    for name, g in df.groupby("run"):
        cells = ["-" if g[c].isna().all() else f"{g[c].mean():.{d}f}" + (f" ± {g[c].std():.{d}f}" if g[c].count() > 1 else "")
                 for c, _, d in cols]
        lines.append(f"| {name} | {len(g)} | " + " | ".join(cells) + " |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not curves:
        return
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for name, logs in curves.items():
        L = pd.concat(logs)
        ev = L.dropna(subset=["eval_p_reward"]).groupby("epoch").mean(numeric_only=True)  # mean over seeds
        axes[0].plot(ev.index, ev["eval_p_reward"], label=name)
        axes[1].plot(ev["calls"] / 1e3, ev["eval_p_reward"], label=name)  # same compute: dense costs more per epoch
        axes[2].plot(ev.index, ev["eval_acc_eval"], label=name)
        tr = L.dropna(subset=["kl_ref"]).groupby("epoch").mean(numeric_only=True)
        axes[3].plot(tr.index, tr["kl_ref"], label=name)
    titles = ["Reward (fixed noise)", "Reward against training cost", "Held-out accuracy (fixed noise)",
              "Drift: KL to the original CTM"]
    for ax, title in zip(axes, titles):
        ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    axes[1].set_xlabel("network calls (thousands)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "curves.png", dpi=160)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "table"])
    ap.add_argument("--name", default="run")
    ap.add_argument("--out", default=str(ROOT / "results_ctm" / "lora"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kind", choices=["cond", "uncond"], default="uncond")
    ap.add_argument("--reward", choices=["dense", "dense_blurry", "dense_fit", "blurry_fit", "terminal", "coca"], default="dense")
    ap.add_argument("--prox", type=float, default=0.0, help="weight of the KL to the original CTM")
    ap.add_argument("--jumps", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--traj", type=int, default=500, help="paths per epoch (a multiple of 5)")
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=125)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--max_kl", type=float, default=0.5, help="stop an epoch's updates beyond this KL to the old policy")
    ap.add_argument("--micro", type=int, default=25, help="images per backward pass; lower it if memory runs out")
    ap.add_argument("--roll_batch", type=int, default=125, help="images per forward pass (a multiple of 5)")
    ap.add_argument("--fp32", action="store_true", help="full precision: slower, but no overflows")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_n", type=int, default=500)
    ap.add_argument("--final_n", type=int, default=5000)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--snap_every", type=int, default=0, help="keep the adapter every N epochs in snaps/ (0: never)")
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    if args.mode == "train" and any(v % 5 for v in (args.traj, args.roll_batch, args.eval_n, args.final_n)):
        raise SystemExit("traj, roll_batch, eval_n and final_n must be multiples of 5 (equal classes)")
    train(args) if args.mode == "train" else table(args)
