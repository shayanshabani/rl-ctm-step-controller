"""Train the base generator: epsilon-prediction UNet32 on CIFAR-10 at the 10 nonzero Karras noise levels.

  .venv/bin/python experiments/train_base.py        -> results/base_unet32_eps_25k.pt  (~17 min on one 2080 Ti)
"""
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from common import DEVICE, T_STEPS, UNet32, karras_sigmas, set_seed

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "base_unet32_eps_25k.pt"


def main(steps=25000, lr=2e-4, batch=128):
    set_seed(0)
    tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])  # [-1, 1]
    data = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=True, download=True, transform=tf)
    loader = DataLoader(data, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    sigmas = karras_sigmas(T_STEPS)
    model = UNet32(base_ch=128, emb_dim=256).to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    it, t0 = iter(loader), time.time()
    for step in range(1, steps + 1):
        try:
            x, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x, _ = next(it)
        x = x.to(DEVICE, non_blocking=True)
        sigma = sigmas[torch.randint(1, T_STEPS + 1, (x.shape[0],), device=DEVICE)].float()
        noise = torch.randn_like(x)
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            eps_pred, _, _ = model(x + sigma.view(-1, 1, 1, 1) * noise, sigma)
            loss = F.mse_loss(eps_pred, noise)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 1000 == 0:
            print(f"step {step}/{steps}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if step % 5000 == 0:
            torch.save(model.state_dict(), OUT)
    torch.save(model.state_dict(), OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
