"""LoRA adapters for the CTM network: every adapted weight W becomes W + B A, with only A and B trained.

The adapter sits on the weight itself (torch parametrization), so the authors' layers run unchanged, including their
up/downsampling convolutions. B starts at zero, so a fresh adapter changes nothing. adapter(net, False) gives the
original pretrained network back.
"""
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

# the layers of every U-Net block: convolutions, attention, and both time embeddings (t and s)
TARGETS = ("conv0", "conv1", "qkv", "proj", "affine", "affine_s")


class LoRA(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        out, rest = weight.shape[0], weight[0].numel()
        self.A = nn.Parameter(torch.empty(rank, rest, device=weight.device))
        self.B = nn.Parameter(torch.zeros(out, rank, device=weight.device))
        nn.init.normal_(self.A, std=1 / rank)  # as in diffusers; with a smaller A the adapter learns far too slowly
        self.on = True

    def forward(self, W):
        return W + (self.B @ self.A).view_as(W) if self.on else W


def add_lora(net, rank):
    """Freeze the network, add adapters, and return their parameters."""
    net.requires_grad_(False)
    layers = [m for name, m in net.named_modules() if name.split(".")[-1] in TARGETS]
    for m in layers:
        parametrize.register_parametrization(m, "weight", LoRA(m.weight, rank))
    return [p for p in net.parameters() if p.requires_grad]


def _loras(net):
    return [(n, m) for n, m in net.named_modules() if isinstance(m, LoRA)]


@contextmanager
def adapter(net, on):
    """Run the block with the adapters switched on or off. Each adapted weight is computed once per block."""
    mods = [m for _, m in _loras(net)]
    old = [m.on for m in mods]
    for m in mods:
        m.on = on
    try:
        with parametrize.cached():
            yield
    finally:
        for m, o in zip(mods, old):
            m.on = o


def lora_state(net):
    return {f"{n}.{k}": v.detach().cpu().clone() for n, m in _loras(net) for k, v in [("A", m.A), ("B", m.B)]}


@torch.no_grad()
def load_lora(net, state):
    mine = {f"{n}.{k}": v for n, m in _loras(net) for k, v in [("A", m.A), ("B", m.B)]}
    if mine.keys() != state.keys():
        raise ValueError("this adapter was made for different layers")
    for k, v in mine.items():
        v.copy_(state[k])
