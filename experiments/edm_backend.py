"""Pretrained EDM generator (Karras et al., 2022) for the RL sampling controller.

The CIFAR-10 EDM networks are the teachers that CTM distils: D(x, σ) is the clean estimate x̂₀
at any noise level, and the probability-flow ODE jump between two levels is

    G(x_t, t, s) = x̂₀ + (σ_s / σ_t) (x_t − x̂₀)                         (Euler / DDIM)

The second action is CTM's γ-sampling knob: jump deterministically to σ_s·sqrt(1 − γ²), then add
fresh noise γ·σ_s·z, so the new state really sits at noise level σ_s (unlike the old steering ω,
which landed below the level the network is told next). γ = 0 is the deterministic ODE sampler,
γ = 1 is consistency-model style "denoise then re-noise".

Same interface as common.Sampler, so train_rl.py and the evaluation scripts work unchanged.
Checkpoints: pretrained/edm-cifar10-32x32-{cond,uncond}-vp.pkl (NVlabs/edm, CC BY-NC-SA 4.0).
"""
import pickle
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from common import DEVICE, T_STEPS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "edm"))  # the pickles need EDM's dnnlib / torch_utils

BOTT_CH = 256              # channels of the 8x8 decoder input block we pool for the policy state
TIME_DIM = T_STEPS + 2     # one-hot noise index + log σ


def edm_sigmas(n=T_STEPS, sigma_min=0.002, sigma_max=80.0, rho=7.0, device=DEVICE):
    """n Karras levels from σ_max = 80 down to 0.002 plus a clean level, indexed clean -> noisy."""
    i = torch.linspace(0, 1, n, device=device)
    sig = (sigma_max ** (1 / rho) + i * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([torch.zeros(1, device=device), sig.flip(0)])


def load_edm(kind="cond"):
    with open(ROOT / "pretrained" / f"edm-cifar10-32x32-{kind}-vp.pkl", "rb") as f:
        net = pickle.load(f)["ema"]
    net.use_fp16 = True  # 2.4x faster on a 2080 Ti, max abs difference 1e-3 on x̂₀
    return net.to(DEVICE).eval().requires_grad_(False)


class EDMSampler:
    def __init__(self, net, sigmas):
        self.net = net
        self.sigmas = sigmas
        self.cond = net.label_dim > 0
        self.labels = None
        self.gen = None
        self._feat = {}
        net.model.dec["8x8_in0"].register_forward_hook(lambda m, i, o: self._feat.__setitem__("b", o))

    def set_labels(self, cls_idx):
        """CIFAR-10 class indices (B,) to condition on; ignored by the unconditional model."""
        self.labels = cls_idx

    def _time_emb(self, idx):
        logs = torch.log(self.sigmas[idx].clamp(min=1e-3)).unsqueeze(-1) / 4
        return torch.cat([F.one_hot(idx, T_STEPS + 1).float(), logs], -1)

    @torch.no_grad()
    def features(self, x_t, idx_t):
        """x̂₀, (unused), pooled-later 8x8 features, time embedding. Clean states (σ = 0) cost no network call."""
        B = x_t.shape[0]
        x0 = x_t.clone()
        bott = torch.zeros(B, BOTT_CH, 8, 8, device=DEVICE)
        live = idx_t > 0
        if live.any():
            lab = None
            if self.cond:
                lab = F.one_hot(self.labels[live], self.net.label_dim).float()
            x0[live] = self.net(x_t[live], self.sigmas[idx_t[live]].float(), lab).float()
            bott[live] = self._feat["b"].float()
        return x0, None, bott, self._time_emb(idx_t)

    @torch.no_grad()
    def step(self, x_t, idx_t, x0, _unused, gamma, dt):
        idx_s = torch.clamp(idx_t - dt, min=0, max=T_STEPS)
        sig_t = self.sigmas[idx_t].float().clamp(min=1e-8).view(-1, 1, 1, 1)
        sig_s = self.sigmas[idx_s].float().view(-1, 1, 1, 1)
        g = gamma.view(-1, 1, 1, 1)
        z = torch.randn(x_t.shape, device=DEVICE, generator=self.gen)
        x_s = x0 + sig_s * torch.sqrt(1 - g ** 2) / sig_t * (x_t - x0) + g * sig_s * z
        return x_s, idx_s

    @torch.no_grad()
    def lookahead(self, x_t, idx_t, x0, k):
        """Clean image after k Euler jumps from the current state, evenly spaced in level index; the first jump uses
        the x̂₀ already computed. k = 1 would be x̂₀ itself; costs k - 1 extra network calls."""
        x, idx = x_t, idx_t
        for j in range(k - 1):
            left = k - j
            dt = torch.div(idx + left - 1, left, rounding_mode="floor")  # ceil(idx / jumps left)
            x, idx = self.step(x, idx, x0, None, torch.zeros(len(x), device=DEVICE), dt)
            x0, _, _, _ = self.features(x, idx)
        return x0

    def init_noise(self, B, generator=None):
        self.gen = generator
        x = torch.randn(B, 3, 32, 32, device=DEVICE, generator=generator)
        return x * self.sigmas[T_STEPS], torch.full((B,), T_STEPS, device=DEVICE, dtype=torch.long)

    @torch.no_grad()
    def sample_fixed(self, B, dt_seq, gamma=0.0, generator=None):
        """Fixed index schedule, no policy (set_labels first for the conditional model)."""
        x, idx = self.init_noise(B, generator)
        nfe = 0
        for dt in dt_seq:
            x0, _, _, _ = self.features(x, idx)
            nfe += 1
            x, idx = self.step(x, idx, x0, None, torch.full((B,), gamma, device=DEVICE),
                               torch.full((B,), dt, device=DEVICE, dtype=torch.long))
            if int(idx.max()) == 0:
                break
        return x, nfe
