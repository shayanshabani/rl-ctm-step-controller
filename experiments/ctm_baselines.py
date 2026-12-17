"""Step 1 of the final plan: the pretrained CTM without RL, at 1, 2, 4 and 8 network calls.

  python experiments/ctm_baselines.py check             # 1-2 min: does the model load and draw the right classes?
  python experiments/ctm_baselines.py run --kind cond   # FID-50k, precision/recall, time; then the 5-class table
  python experiments/ctm_baselines.py run --kind uncond
  python experiments/ctm_baselines.py table             # results_ctm/baselines.md from the JSON files

Sampler: the authors' "exact" sampler, n deterministic jumps between n + 1 Karras levels from 80 to 0.002.
`run` writes results_ctm/baselines_{kind}.json after every row and skips rows that are already there, so it can be
stopped and restarted at any time.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torchvision

from common import DEVICE, SELECTED_CLASSES, SELECTED_INDICES, EvalClassifier, RewardClassifier, to_uint8
from ctm_backend import CTMSampler, ctm_sigmas, load_ctm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results_ctm"

# FID-50k in the authors' own training logs for exactly these two files (exact sampler, raw weights, seed 42)
AUTHORS_FID = {"cond": {1: 1.726, 2: 1.616, 18: 2.124}, "uncond": {1: 1.937, 2: 1.877, 4: 1.860, 18: 2.371}}
FID_TOL = 0.15


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def sample(net, nfe, labels, batch, seed):
    """uint8 images for the given class labels (ignored by the unconditional model), and seconds per 1,000 images."""
    sampler = CTMSampler(net, ctm_sigmas(nfe))
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    imgs, secs = [], 0.0
    for lab in labels.split(batch):
        sampler.set_labels(lab.to(DEVICE))
        sync(); t0 = time.time()
        x, used = sampler.sample_fixed(len(lab), [1] * nfe, generator=g)
        sync(); secs += time.time() - t0
        assert used == nfe
        imgs.append(to_uint8(x).cpu())
    assert sampler.calls == nfe * len(labels)
    return torch.cat(imgs), 1000 * secs / len(labels)


def prob_of(clf, u8, labels, batch=250):
    """Per image: probability of its label, and whether the label is the top class."""
    p, hit = [], []
    for x, lab in zip(u8.split(batch), labels.split(batch)):
        probs = clf.probs(x.to(DEVICE).float() / 127.5 - 1).cpu()
        p.append(probs[torch.arange(len(lab)), lab])
        hit.append((probs.argmax(-1) == lab).float())
    return torch.cat(p), torch.cat(hit)


def fid_prc(u8, ref, prc_n=10000):
    """FID of all images; precision/recall on at most 10k of them (its distance matrix does not fit in RAM at 50k)."""
    import torch_fidelity
    from eval_fid import PRC_REF_N, U8, cifar_train_u8
    full = cifar_train_u8(None if ref == "all10" else SELECTED_INDICES)
    sub = full[torch.randperm(len(full), generator=torch.Generator().manual_seed(0))[:PRC_REF_N]]
    gen = u8[torch.randperm(len(u8), generator=torch.Generator().manual_seed(0))[:prc_n]]
    kw = dict(cuda=DEVICE == "cuda", verbose=False, cache=True, batch_size=50)  # same names as eval_fid.py: shared cache
    fid = torch_fidelity.calculate_metrics(input1=U8(u8), input2=U8(full), fid=True,
                                           input2_cache_name=f"cifar10_train_{ref}", **kw)
    prc = torch_fidelity.calculate_metrics(input1=U8(gen), input2=U8(sub), prc=True,
                                           input2_cache_name=f"cifar10_train_{ref}_sub{PRC_REF_N}", **kw)
    return {"fid": fid["frechet_inception_distance"], "precision": prc["precision"], "recall": prc["recall"]}


def save_grid(u8, path, nrow):
    path.parent.mkdir(parents=True, exist_ok=True)
    torchvision.utils.save_image(u8.float() / 255, path, nrow=nrow)


def check():
    """Fails loudly if the weights, the wrapper or the classifiers are wrong. 100 images per step count."""
    net = load_ctm("cond")
    E = EvalClassifier()
    labels = torch.arange(10).repeat(10)
    ok = True
    for nfe in [1, 2, 4]:
        u8, sec = sample(net, nfe, labels, batch=100 if DEVICE == "cuda" else 10, seed=0)
        acc = float(prob_of(E, u8, labels)[1].mean())
        save_grid(u8, OUT / f"check_cond_nfe{nfe}.png", nrow=10)
        ok &= acc >= 0.9
        print(f"NFE {nfe}: held-out accuracy {acc:.2f} (need 0.90), {sec:.1f} s per 1,000 images", flush=True)
    load_ctm("uncond")
    print("unconditional checkpoint loads")
    print(f"device: {DEVICE}" + ("" if DEVICE == "cuda" else "  <-- no GPU found, do not start `run` here"))
    print("CHECK PASSED" if ok else "CHECK FAILED: do not start `run`, send this output to the team")
    raise SystemExit(0 if ok else 1)


def run(a):
    OUT.mkdir(exist_ok=True)
    path = OUT / f"baselines_{a.kind}.json"
    res = json.load(open(path)) if path.exists() else {"fid50k": {}, "sel5": {}}

    def save():
        json.dump(res, open(path, "w"), indent=2)

    net = load_ctm(a.kind)
    # 1. the standard number: all 10 classes, FID-50k
    labels = torch.randint(0, 10, (a.n,), generator=torch.Generator().manual_seed(42))
    for nfe in a.nfe:
        if res["fid50k"].get(str(nfe), {}).get("n") == a.n:
            continue
        u8, sec = sample(net, nfe, labels, a.batch, seed=42)
        row = {"nfe": nfe, "n": a.n, "s_per_1k": sec, **fid_prc(u8, "all10")}
        want = AUTHORS_FID[a.kind].get(nfe)
        if want and a.n == 50000:
            row["authors_fid"] = want
            row["matches_authors"] = abs(row["fid"] - want) <= FID_TOL
        res["fid50k"][str(nfe)] = row
        save()
        save_grid(u8[:100], OUT / f"samples_{a.kind}_nfe{nfe}.png", nrow=10)
        print(a.kind, row, flush=True)
    if a.kind == "uncond":
        return

    # 2. the midterm's setup: 5 target classes, 1,000 images each, ResNet reward and held-out ViT judge, FID-5k.
    #    "real" = CIFAR-10 test images: how much reward is left to gain for fine-tuning?
    labels = torch.tensor(SELECTED_INDICES).repeat_interleave(a.per_class)
    Q, E = RewardClassifier(), EvalClassifier()
    for key in ["real"] + [str(n) for n in a.nfe]:
        if res["sel5"].get(key, {}).get("n") == len(labels):
            continue
        row = {"n": len(labels)}
        if key == "real":
            from eval_fid import DATA_ROOT
            ds = torchvision.datasets.CIFAR10(DATA_ROOT, train=False, download=False)
            y = torch.tensor(ds.targets)
            pick = torch.cat([torch.nonzero(y == c)[:a.per_class, 0] for c in SELECTED_INDICES])
            u8 = torch.from_numpy(ds.data).permute(0, 3, 1, 2)[pick].contiguous()
        else:
            u8, _ = sample(net, int(key), labels, a.batch, seed=999)
            row.update(fid_prc(u8, "sel5"))
        p, _ = prob_of(Q, u8, labels)
        _, hit = prob_of(E, u8, labels)
        row.update(p_reward=float(p.mean()), acc_eval=float(hit.mean()))
        for k, name in enumerate(SELECTED_CLASSES):
            m = labels == SELECTED_INDICES[k]
            row[f"p_reward_{name}"], row[f"acc_eval_{name}"] = float(p[m].mean()), float(hit[m].mean())
        res["sel5"][key] = row
        save()
        print("5 classes", key, row, flush=True)


def table():
    lines = ["# CTM baselines (no RL)", "", "Made by `experiments/ctm_baselines.py table`.", "",
             "| Model | NFE | FID | Authors' FID | Precision | Recall | s per 1,000 images |", "|---|---|---|---|---|---|---|"]
    bad, n_seen, compared = [], set(), 0
    sel5 = {}
    for kind in ["cond", "uncond"]:
        path = OUT / f"baselines_{kind}.json"
        if not path.exists():
            continue
        res = json.load(open(path))
        sel5 = sel5 or res["sel5"]
        for r in sorted(res["fid50k"].values(), key=lambda r: r["nfe"]):
            n_seen.add(r["n"])
            lines.append(f"| {kind} | {r['nfe']} | {r['fid']:.2f} | {r.get('authors_fid', '-')} | {r['precision']:.3f} | "
                         f"{r['recall']:.3f} | {r['s_per_1k']:.1f} |")
            compared += "matches_authors" in r
            if r.get("matches_authors") is False:
                bad.append(f"{kind} NFE {r['nfe']}")
    lines += ["", f"Generated images per row: {sorted(n_seen)}. Precision/recall use 10,000 of them against 10,000 real images."]
    if sel5:
        lines += ["", "5 target classes, the setup of the midterm:", "",
                  "| NFE | P(target), reward | Held-out accuracy | FID-5k | Precision | Recall |", "|---|---|---|---|---|---|"]
        for key, r in sel5.items():
            q = [f"{r[k]:.{d}f}" if k in r else "-" for k, d in [("fid", 2), ("precision", 3), ("recall", 3)]]
            lines.append(f"| {key} | {r['p_reward']:.3f} | {100 * r['acc_eval']:.1f} % | {' | '.join(q)} |")
    lines += ["", f"**Does not match the authors (more than {FID_TOL} off): {', '.join(bad)}**" if bad else
              f"All {compared} rows with an authors' value are within {FID_TOL} FID of it." if compared else
              "No row can be compared with the authors yet (needs 50,000 images)."]
    (OUT / "baselines.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "run", "table"])
    ap.add_argument("--kind", choices=["cond", "uncond"], default="cond")
    ap.add_argument("--nfe", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--n", type=int, default=50000, help="images for FID (lower only for a test run)")
    ap.add_argument("--per_class", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=250)
    a = ap.parse_args()
    {"check": check, "run": lambda: run(a), "table": table}[a.mode]()
