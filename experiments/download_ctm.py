"""Download the authors' CIFAR-10 CTM checkpoints into pretrained/ and verify them (2 x 230 MB, standard library only).

  python experiments/download_ctm.py              # both models
  python experiments/download_ctm.py cond         # only one
Source: the Google Drive folder linked in github.com/Kim-Dongjun/ctm-cifar10 (model043000.pt, model095000.pt).
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {  # kind: (Google Drive id, sha256)
    "cond": ("1soF7IKQ87nAuCyI6kcgwNwUl16tyylnn", "b5cbc8f2e73f38c1841106eadad13f238f2fb93b0bcec3b19a055b382e3d74ab"),
    "uncond": ("1VZxGNFTuyEKbngKioUbxGHGeWRD_Oy7O", "17943d16469e90e94e9df9dc9e28d9a700e7f9d15c7bc90706058dd92d9a0ee1"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(kinds):
    (ROOT / "pretrained").mkdir(exist_ok=True)
    for kind in kinds:
        gid, want = FILES[kind]
        path = ROOT / "pretrained" / f"ctm-cifar10-{kind}.pt"
        if path.exists() and sha256(path) == want:
            print(f"{path.name}: already there, checksum OK")
            continue
        print(f"{path.name}: downloading ...", flush=True)
        tmp = path.with_suffix(".part")
        url = f"https://drive.usercontent.google.com/download?id={gid}&export=download&confirm=t"
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        if sha256(tmp) != want:
            tmp.unlink()
            sys.exit(f"{path.name}: wrong checksum (Google Drive may have sent an error page or hit its daily limit). "
                     f"Download it in a browser from https://drive.google.com/file/d/{gid}/view and save it as {path}")
        tmp.replace(path)
        print(f"{path.name}: done, checksum OK")


if __name__ == "__main__":
    kinds = sys.argv[1:] or list(FILES)
    if any(k not in FILES for k in kinds):
        sys.exit(f"usage: download_ctm.py [{'] ['.join(FILES)}]")
    main(kinds)
