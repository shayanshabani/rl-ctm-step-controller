"""Shared pieces for the RL-CTM CIFAR-10 testbed.

  * Generator: small epsilon-prediction U-Net (UNet32) trained on 10 discrete
    Karras noise levels (train_base.py); index T is the noisiest level, 0 is clean.
  * Sampler: DDIM-style jumps between noise indices, with an optional steering knob.
  * Policy / value nets for the PPO sampling controller.
  * Reward oracle (ResNet-18) and a held-out judge (ViT-B/16) that is never used for training.
  * PPO masks steps taken after a trajectory has finished (see train_rl.py), and the ablation
    factors are independent switches: control_dt, control_omega, reward in {terminal, dense},
    and one shared step cost eta.
"""
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# number of noise levels; RLCTM_LEVELS=37 gives a finer grid that contains the 10-level one (every 4th level).
# Step choices: powers of two below T_STEPS, plus T_STEPS (one jump to the end); [1, 2, 4, 8, 10] for 10 levels.
T_STEPS = int(os.environ.get("RLCTM_LEVELS", 10))
DT_CHOICES = [2 ** k for k in range(T_STEPS.bit_length()) if 2 ** k < T_STEPS] + [T_STEPS]
SELECTED_CLASSES = ["airplane", "automobile", "bird", "cat", "frog"]
SELECTED_INDICES = [0, 1, 2, 3, 6]
NUM_TASKS = len(SELECTED_CLASSES)


def karras_sigmas(n, sigma_min=0.002, sigma_max=80.0, rho=7.0, device=DEVICE):
    """n Karras noise levels plus a clean level, indexed clean -> noisy.

    Result: SIGMAS[0] = 0, SIGMAS[1] = 0.002, ..., SIGMAS[n] = 45.31.
    """
    i = torch.linspace(0, 1, n + 1, device=device)[1:]
    sig = (sigma_max ** (1 / rho) + i * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([torch.zeros(1, device=device), sig.flip(0)])


# --------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / (half - 1))
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, ch: int, emb_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, ch)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class UNet32(nn.Module):
    def __init__(self, base_ch=128, emb_dim=256):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(emb_dim)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim * 4), nn.SiLU(), nn.Linear(emb_dim * 4, emb_dim))
        self.in_conv = nn.Conv2d(3, base_ch, 3, padding=1)
        self.rb1 = ResBlock(base_ch, emb_dim)
        self.down1 = Down(base_ch)
        self.rb2 = ResBlock(base_ch, emb_dim)
        self.down2 = Down(base_ch)
        self.mid1 = ResBlock(base_ch, emb_dim)
        self.mid2 = ResBlock(base_ch, emb_dim)
        self.up2 = Up(base_ch)
        self.rb_up2 = ResBlock(base_ch, emb_dim)
        self.up1 = Up(base_ch)
        self.rb_up1 = ResBlock(base_ch, emb_dim)
        self.out_norm = nn.GroupNorm(8, base_ch)
        self.out_conv = nn.Conv2d(base_ch, 3, 3, padding=1)

    def forward(self, x, sigma):
        te = self.time_emb(sigma)
        emb = self.mlp(te)
        h = self.in_conv(x)
        h = self.rb1(h, emb)
        h = self.down1(h)
        h = self.rb2(h, emb)
        h = self.down2(h)
        h = self.mid1(h, emb)
        h = self.mid2(h, emb)
        bottleneck = h
        h = self.up2(h)
        h = self.rb_up2(h, emb)
        h = self.up1(h)
        h = self.rb_up1(h, emb)
        eps = self.out_conv(F.silu(self.out_norm(h)))
        return eps, bottleneck, te


class NavigatorPolicy(nn.Module):
    def __init__(self, bottleneck_ch=128, time_dim=256, hidden=256, dt_classes=5, num_tasks=5):
        super().__init__()
        self.task_emb = nn.Embedding(num_tasks, 32)
        input_dim = bottleneck_ch + time_dim + 32
        self.fc = nn.Sequential(nn.Linear(input_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.omega_head = nn.Linear(hidden, 1)
        self.dt_head = nn.Linear(hidden, dt_classes)
        self.omega_log_std = nn.Parameter(torch.tensor(-0.5))

    def forward(self, bottleneck_feat, time_emb, task_idx):
        b = bottleneck_feat.mean(dim=(2, 3))
        h = self.fc(torch.cat([b, time_emb, self.task_emb(task_idx)], dim=-1))
        return self.omega_head(h).squeeze(-1), self.dt_head(h)


class ValueNet(nn.Module):
    def __init__(self, bottleneck_ch=128, time_dim=256, hidden=256, num_tasks=5):
        super().__init__()
        self.task_emb = nn.Embedding(num_tasks, 32)
        input_dim = bottleneck_ch + time_dim + 32
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, bottleneck_feat, time_emb, task_idx):
        b = bottleneck_feat.mean(dim=(2, 3))
        return self.net(torch.cat([b, time_emb, self.task_emb(task_idx)], dim=-1)).squeeze(-1)


def load_base_model(ckpt: Path):
    m = UNet32(base_ch=128, emb_dim=256).to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.eval().requires_grad_(False)


# --------------------------------------------------------------------------
# Oracles: reward classifier + held-out evaluation classifier
# --------------------------------------------------------------------------
class RewardClassifier:
    """ResNet-18 CIFAR-10 classifier (timm hf_hub:FredMell/resnet18-cifar10), 224px input."""

    def __init__(self, model_id="hf_hub:FredMell/resnet18-cifar10"):
        import timm
        from timm.data import resolve_data_config
        self.net = timm.create_model(model_id, pretrained=True).to(DEVICE)
        self.net.eval().requires_grad_(False)
        cfg = resolve_data_config({}, model=self.net)
        self.size = cfg["input_size"][1:]
        self.mean = torch.tensor(cfg["mean"], device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=DEVICE).view(1, 3, 1, 1)

    @torch.no_grad()
    def probs(self, x_pm1, chunk=64):
        # chunked: a 224px ViT on 250 images at once ran the shared GPUs out of memory
        out = []
        for i in range(0, x_pm1.shape[0], chunk):
            x = ((x_pm1[i:i + chunk].clamp(-1, 1) + 1) / 2)
            x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
            out.append(torch.softmax(self.net((x - self.mean) / self.std), dim=-1))
        return torch.cat(out)


class EvalClassifier(RewardClassifier):
    """Held-out judge, never used for reward: a ViT-B/16 fine-tuned on CIFAR-10 (different architecture family).

    Weights: huggingface.co/edadaltocg/vit_base_patch16_224_in21k_ft_cifar10 (state dict only; its
    config names an architecture tag newer timm does not parse, so we build the model ourselves).
    """

    def __init__(self, repo="edadaltocg/vit_base_patch16_224_in21k_ft_cifar10"):
        import timm
        from huggingface_hub import hf_hub_download
        self.net = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=10)
        sd = torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        self.net.load_state_dict(sd)
        self.net.to(DEVICE).eval().requires_grad_(False)
        self.size = (224, 224)
        self.mean = torch.full((1, 3, 1, 1), 0.5, device=DEVICE)
        self.std = torch.full((1, 3, 1, 1), 0.5, device=DEVICE)


# --------------------------------------------------------------------------
# Sampler
# --------------------------------------------------------------------------
class Sampler:
    def __init__(self, base_model, sigmas):
        self.model = base_model
        self.sigmas = sigmas

    @torch.no_grad()
    def features(self, x_t, idx_t):
        sigma_t = self.sigmas[idx_t].float()
        eps, bott, te = self.model(x_t, sigma_t)
        x0 = x_t - sigma_t.view(-1, 1, 1, 1) * eps
        return x0, eps, bott, te

    @torch.no_grad()
    def step(self, x_t, idx_t, x0, eps, omega, dt):
        """Steered DDIM jump: x_s = x0 + sigma_s*eps + omega*(x0 - x_t)."""
        idx_s = torch.clamp(idx_t - dt, min=0, max=T_STEPS)
        sigma_s = self.sigmas[idx_s].float()
        x_nat = x0 + sigma_s.view(-1, 1, 1, 1) * eps
        x_s = x_nat + omega.view(-1, 1, 1, 1) * (x0 - x_t)
        return x_s, idx_s

    def init_noise(self, B, generator=None):
        x = torch.randn(B, 3, 32, 32, device=DEVICE, generator=generator)
        return x * self.sigmas[T_STEPS], torch.full((B,), T_STEPS, device=DEVICE, dtype=torch.long)

    @torch.no_grad()
    def sample_fixed(self, B, dt_seq, omega=0.0, generator=None):
        """Teacher-style sampling with a fixed index schedule (no policy)."""
        x, idx = self.init_noise(B, generator)
        nfe = 0
        for dt in dt_seq:
            x0, eps, _, _ = self.features(x, idx)
            nfe += 1
            x, idx = self.step(x, idx, x0, eps, torch.full((B,), omega, device=DEVICE),
                               torch.full((B,), dt, device=DEVICE, dtype=torch.long))
            if int(idx.max()) == 0:
                break
        return x, nfe


def to_uint8(x_pm1):
    return ((x_pm1.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
