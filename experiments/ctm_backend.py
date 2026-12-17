"""Pretrained CTM generator (Kim et al., 2024) for the RL experiments.

One network call jumps from noise level t to any lower level s:

    G(x_t, t, s) = (s/t) x_t + (1 - s/t) g(x_t, t, s),    g = c_skip(t) x_t + c_out(t) F(c_in(t) x_t, t, s)

with EDM's c_skip, c_out, c_in. The clean estimate is x̂₀(x_t, t) = G(x_t, t, σ_min): CTM never jumps to σ = 0, its end
point is σ_min = 0.002. So in this backend the "clean" level (index 0) is σ_min, not 0.

Differences from EDM that matter for the experiments:
  * In EDM one call gives x̂₀ and every jump. In CTM x̂₀ and a jump to s > σ_min are two different calls. A fixed
    schedule with K jumps costs K calls (sample_fixed), but a rollout that also looks at x̂₀ at every state
    (features + step) costs 2K - 1. CTMSampler.calls counts every real network call.
  * CTM was trained on the 18 Karras levels from 80 to 0.002, so set RLCTM_LEVELS=17 (17 jumps between 18 levels) for
    anything that picks levels from a grid; then every level is one the network has seen.

Same interface as edm_backend.EDMSampler. Checkpoints: experiments/download_ctm.py.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DEVICE, T_STEPS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "ctm"))
from ctm_networks import SongUNet  # noqa: E402

SIGMA_MIN, SIGMA_MAX, SIGMA_DATA, RHO = 0.002, 80.0, 0.5, 7.0
BOTT_CH = 256              # channels of the 8x8 decoder input block we pool for the policy state
TIME_DIM = T_STEPS + 2     # one-hot noise index + log σ


def ctm_sigmas(n=T_STEPS, device=DEVICE):
    """n + 1 Karras levels, indexed clean -> noisy: [σ_min = 0.002, ..., σ_max = 80], so n jumps of size 1 go from
    noise to the end point. Same levels as the authors' exact sampler with n steps."""
    i = torch.linspace(0, 1, n + 1, dtype=torch.float64)
    sig = (SIGMA_MAX ** (1 / RHO) + i * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    return sig.flip(0).float().to(device)


class CTMNet(nn.Module):
    """The authors' EDMPrecond_CTM + KarrasDenoiser.get_denoised_and_G in one module (same parameter names)."""

    def __init__(self, label_dim, use_fp16=True):
        super().__init__()
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.model = SongUNet(img_resolution=32, in_channels=3, out_channels=3, label_dim=label_dim,
                              training_mode="ctm", resample_filter=[1, 1], channel_mult_noise=1,
                              encoder_type="standard", embedding_type="positional")

    def forward(self, x, t, s, labels=None):
        """G(x, t, s). x: (B,3,32,32); t, s: (B,) noise levels with s <= t; labels: (B,) class indices if conditional."""
        r = (s.float() / t.float()).view(-1, 1, 1, 1)
        return r * x.float() + (1 - r) * self.g(x, t, s, labels)

    def denoiser(self, x, t, labels=None):
        """g(x, t, t): CTM's estimate of the posterior mean E[x_0 | x_t], i.e. what EDM's network returns. One call."""
        return self.g(x, t, t, labels)

    def g(self, x, t, s, labels=None):
        x = x.float()
        t, s = t.float().view(-1, 1, 1, 1), s.float().view(-1, 1, 1, 1)
        onehot = None
        if self.label_dim:
            if labels is None:
                raise ValueError("the conditional CTM needs labels")
            onehot = F.one_hot(labels, self.label_dim).float()
        var = t ** 2 + SIGMA_DATA ** 2
        dtype = torch.float16 if self.use_fp16 and x.is_cuda else torch.float32
        out = self.model((x / var.sqrt()).to(dtype), t.flatten().log() / 4, s.flatten().log() / 4, onehot).float()
        return SIGMA_DATA ** 2 / var * x + t * SIGMA_DATA / var.sqrt() * out


def load_ctm(kind="cond", path=None, use_fp16=True):
    path = Path(path) if path else ROOT / "pretrained" / f"ctm-cifar10-{kind}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run: python experiments/download_ctm.py")
    net = CTMNet(label_dim=10 if kind == "cond" else 0, use_fp16=use_fp16)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))  # strict: any mismatch is an error
    return net.to(DEVICE).eval().requires_grad_(False)


class CTMSampler:
    def __init__(self, net, sigmas):
        self.net = net
        self.sigmas = sigmas
        self.cond = net.label_dim > 0
        self.labels = None
        self.gen = None
        self.calls = 0  # network calls so far, counted per image
        self._feat = {}
        net.model.dec["8x8_in0"].register_forward_hook(lambda m, i, o: self._feat.__setitem__("b", o))

    def set_labels(self, cls_idx):
        """CIFAR-10 class indices (B,) to condition on; ignored by the unconditional model."""
        self.labels = cls_idx

    def G(self, x, t, s, mask=None):
        """One network call per image. mask: rows of the batch that x, t, s belong to (to pick their labels)."""
        lab = None
        if self.cond:
            lab = self.labels if mask is None else self.labels[mask]
        self.calls += x.shape[0]
        return self.net(x, t, s, lab)

    def _time_emb(self, idx):
        logs = torch.log(self.sigmas[idx]).unsqueeze(-1) / 4
        return torch.cat([F.one_hot(idx, len(self.sigmas)).float(), logs], -1)

    @torch.no_grad()
    def features(self, x_t, idx_t):
        """x̂₀ = G(x_t, t, σ_min), (unused), 8x8 features of that call, time embedding. Clean states cost no call."""
        x0 = x_t.clone()
        bott = torch.zeros(x_t.shape[0], BOTT_CH, 8, 8, device=x_t.device)
        live = idx_t > 0
        if live.any():
            t = self.sigmas[idx_t[live]]
            x0[live] = self.G(x_t[live], t, torch.full_like(t, SIGMA_MIN), live)
            bott[live] = self._feat["b"].float()
        return x0, None, bott, self._time_emb(idx_t)

    def _gamma_jump(self, x, t, s_next, gamma, mask=None):
        """CTM's γ-sampling: jump to s <= s_next, then add noise back up to level s_next (the authors' formula)."""
        s = torch.sqrt(1 - gamma ** 2) * (s_next - SIGMA_MIN) + SIGMA_MIN
        x = self.G(x, t, s, mask)
        if bool((gamma > 0).any()):
            std = (s_next ** 2 - s ** 2).clamp(min=0).sqrt().view(-1, 1, 1, 1)
            x = x + std * torch.randn(x.shape, device=x.device, generator=self.gen)
        return x

    @torch.no_grad()
    def step(self, x_t, idx_t, x0, _unused, gamma, dt):
        """Jump dt levels down. A jump to the end point returns x0 from features(), so it costs no second call."""
        idx_s = torch.clamp(idx_t - dt, min=0)
        x_s = x0.clone()
        go = (idx_s > 0) & (idx_s < idx_t)
        if go.any():
            x_s[go] = self._gamma_jump(x_t[go], self.sigmas[idx_t[go]], self.sigmas[idx_s[go]], gamma[go], go)
        stay = idx_s == idx_t
        x_s[stay] = x_t[stay]
        return x_s, idx_s

    def init_noise(self, B, generator=None):
        self.gen = generator
        n = len(self.sigmas) - 1
        x = torch.randn(B, 3, 32, 32, device=self.sigmas.device, generator=generator)
        return x * self.sigmas[n], torch.full((B,), n, device=self.sigmas.device, dtype=torch.long)

    @torch.no_grad()
    def sample_fixed(self, B, dt_seq, gamma=0.0, generator=None):
        """Fixed index schedule without looking at x̂₀: exactly one call per jump. Returns the images and the NFE."""
        x, idx = self.init_noise(B, generator)
        i, nfe = int(idx[0]), 0
        for dt in dt_seq:
            j = max(i - dt, 0)
            x = self._gamma_jump(x, self.sigmas[i].expand(B), self.sigmas[j].expand(B),
                                 torch.full((B,), float(gamma), device=x.device))
            i, nfe = j, nfe + 1
            if i == 0:
                break
        return x, nfe
