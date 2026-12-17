"""FID / KID / precision-recall for saved samples, plus a no-RL NFE sweep of the base sampler.

  python experiments/eval_fid.py sweep            # no-RL sweep of the base sampler, NFE 1..10
  python experiments/eval_fid.py runs results/runs  # every run dir with final_samples.pt
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch_fidelity
import torchvision
from torch.utils.data import Dataset

from common import (DEVICE, SELECTED_INDICES, T_STEPS, Sampler, karras_sigmas,
                    load_base_model, set_seed, to_uint8)

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = str(ROOT / "data")
BASE_CKPT = ROOT / "results/base_unet32_eps_25k.pt"


class U8(Dataset):
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def cifar_train_u8(classes=None):
    ds = torchvision.datasets.CIFAR10(DATA_ROOT, train=True, download=False)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    if classes is not None:
        y = torch.tensor(ds.targets)
        x = x[torch.isin(y, torch.tensor(classes))]
    return x


_REF = {}


PRC_REF_N = 10000  # precision/recall builds an N x N distance matrix; 50k reference ran the host out of RAM


def metrics(gen_u8, ref_name):
    if ref_name not in _REF:
        full = cifar_train_u8(None if ref_name == "all10" else SELECTED_INDICES)
        sub = full[torch.randperm(len(full), generator=torch.Generator().manual_seed(0))[:PRC_REF_N]]
        _REF[ref_name] = (U8(full), U8(sub))
    full, sub = _REF[ref_name]
    kw = dict(cuda=DEVICE == "cuda", verbose=False, cache=True, batch_size=50)
    fid = torch_fidelity.calculate_metrics(input1=U8(gen_u8), input2=full, fid=True,
                                           input2_cache_name=f"cifar10_train_{ref_name}", **kw)
    prc = torch_fidelity.calculate_metrics(input1=U8(gen_u8), input2=sub, prc=True,
                                           input2_cache_name=f"cifar10_train_{ref_name}_sub{PRC_REF_N}", **kw)
    return {f"fid_{ref_name}": fid["frechet_inception_distance"],
            f"precision_{ref_name}": prc["precision"], f"recall_{ref_name}": prc["recall"]}


SCHEDULES = {1: [10], 2: [8, 2], 3: [4, 4, 2], 5: [2] * 5, 10: [1] * 10}


def sweep(n=5000, out=None):
    out = out or ROOT / "results/teacher_sweep.json"
    set_seed(0)
    model = load_base_model(BASE_CKPT)
    rows = []
    for sched_name in ["fixed"]:  # "fixed" = the fixed Δt schedules in SCHEDULES (no learned controller)
        sampler = Sampler(model, karras_sigmas(T_STEPS))
        for nfe, seq in SCHEDULES.items():
            g = torch.Generator(device=DEVICE).manual_seed(7)
            imgs = []
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(n // 250):
                x, _ = sampler.sample_fixed(250, seq, generator=g)
                imgs.append(to_uint8(x).cpu())
            torch.cuda.synchronize(); wall = time.time() - t0
            imgs = torch.cat(imgs)
            torchvision.utils.save_image(imgs[:64].float() / 255, ROOT / f"results/teacher_{sched_name}_nfe{nfe}.png", nrow=8)
            row = {"schedule": sched_name, "nfe": nfe, "wall_s_per_1k": wall / n * 1000, **metrics(imgs, "all10")}
            print(row, flush=True)
            rows.append(row)
    json.dump(rows, open(out, "w"), indent=2)


def runs(root):
    for d in sorted(Path(root).iterdir()):
        f = d / "final_samples.pt"
        if not f.exists() or (d / "fid.json").exists():
            continue
        imgs = to_uint8(torch.load(f)["images"])
        r = {**metrics(imgs, "all10"), **metrics(imgs, "sel5")}
        json.dump(r, open(d / "fid.json", "w"), indent=2)
        torchvision.utils.save_image(imgs[::max(1, len(imgs) // 50)][:50].float() / 255, d / "samples.png", nrow=10)
        print(d.name, r, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "sweep":
        sweep()
    else:
        runs(sys.argv[2])
