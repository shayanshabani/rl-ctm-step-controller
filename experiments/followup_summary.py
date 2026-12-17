"""Summary of the follow-up experiments (run_followup.sh, edm_headroom.py) for the deck and docs.

  .venv/bin/python experiments/followup_summary.py
Writes results_edm/followup.json
"""
import glob
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_edm"


def load(p, default=None):
    p = Path(p)
    return json.load(open(p)) if p.exists() else default


FULLS = load(RES / "schedules_full_cond.json", [])


def best_full(n, key):
    rn = [r for r in FULLS if r["nfe"] == n]
    if not rn:
        return None
    return max(rn, key=lambda r: r[key]) if key == "acc_eval" else min(rn, key=lambda r: r[key])


def hull(nfe, key="acc_eval", pts=None):
    """Best random mix of two fixed schedules at this average NFE (same rule as the deck's slide 7).

    pts: {nfe: best value} of the fixed schedules; default the 10-level screen."""
    sign = 1 if key == "acc_eval" else -1
    if pts is None:
        pts = {n: best_full(n, key)[key] for n in range(1, 11) if best_full(n, key)}
    pts = [(n, sign * v) for n, v in sorted(pts.items())]
    best = max([v for n, v in pts if n == nfe], default=float("-inf"))
    for (n1, v1), (n2, v2) in itertools.combinations(pts, 2):
        if n1 <= nfe <= n2:
            best = max(best, v1 + (nfe - n1) / (n2 - n1) * (v2 - v1))
    return sign * best


def runs(root, name):
    out = []
    for d in sorted(glob.glob(str(root / f"{name}_s*"))):
        f = load(Path(d) / "final_eval.json")
        if f:
            out.append({"run": Path(d).name, **f, **load(Path(d) / "fid.json", {})})
    return out


def train_stats(root, name):
    """Raw advantage std over the first 30 epochs and epochs until train P(target) reaches 95% of its final level."""
    std, conv = [], []
    for p in glob.glob(str(root / f"{name}_s*" / "train_log.csv")):
        df = pd.read_csv(p)
        if len(df) < 150:
            continue
        std.append(df["adv_std_raw"].iloc[:30].mean())
        sm = df["train_p_final"].rolling(10, min_periods=1).mean()
        conv.append(int(df["epoch"][np.argmax(sm.values >= 0.95 * sm.iloc[-30:].mean())]))
    return {"adv_std_first30": float(np.mean(std)) if std else None,
            "epochs_to_95pct": float(np.mean(conv)) if conv else None}


def setting(root, name):
    rs = runs(root, name)
    if not rs:
        return None
    med = np.median([r["nfe"] for r in rs])
    for r in rs:
        r["stalled"] = bool(r["nfe"] < 0.75 * med)
        r["gain_acc"] = 100 * (r["acc_eval"] - hull(r["nfe"]))
        if "fid_sel5" in r:
            r["gain_fid"] = r["fid_sel5"] - hull(r["nfe"], "fid_sel5")
    keep = ["run", "acc_eval", "p_reward", "nfe", "fid_sel5", "stalled", "gain_acc", "gain_fid"]
    return {"n": len(rs), "acc": float(np.mean([r["acc_eval"] for r in rs])),
            "nfe": float(np.mean([r["nfe"] for r in rs])),
            "fid": float(np.mean([r["fid_sel5"] for r in rs])) if all("fid_sel5" in r for r in rs) else None,
            "n_stalled": sum(r["stalled"] for r in rs), **train_stats(root, name),
            "runs": [{k: r[k] for k in keep if k in r} for r in rs]}


def main():
    out = {}
    # exp 1: headroom
    out["headroom"] = (load(RES / "headroom.json") or {}).get("by_nfe")
    # exp 3: look-ahead dense reward vs x̂₀ dense vs terminal, same step costs
    out["lookahead"] = {e: {k: setting(RES / "runs", f"{k}_eta{e}") for k in ["EAL_D", "EA_D", "EA_T"]}
                        for e in ["3e-2", "1e-1", "1.5e-1"]}
    # exp 2: 37-level grid
    fb = load(RES / "fine_baselines.json", {"final": {}})
    base = {}
    for r in fb["final"].values():
        base.setdefault(r["kind"], {})[r["nfe"]] = {k: r[k] for k in ["schedule", "acc_eval", "fid_sel5", "p_reward"]}
    fine_runs = {e: setting(RES / "runs_fine", f"EF_T_eta{e}") for e in ["1e-2", "3e-2", "1e-1"]}
    # also against the best fixed schedule on the 37-level grid itself (Karras, coarse-mapped, random search, and
    # the 10-level screen, whose levels are every 4th fine level)
    for key, sign in [("acc_eval", 1), ("fid_sel5", -1)]:
        pts = {n: best_full(n, key)[key] for n in range(1, 11) if best_full(n, key)}
        for kind in base.values():
            for n, r in kind.items():
                if key in r and (n not in pts or sign * r[key] > sign * pts[n]):
                    pts[n] = r[key]
        for st in fine_runs.values():
            for r in (st or {}).get("runs", []):
                if key in r:
                    d = r[key] - hull(r["nfe"], key, pts)
                    r["gain_acc_fine" if key == "acc_eval" else "gain_fid_fine"] = 100 * d if sign > 0 else d
    out["fine"] = {"runs": fine_runs,
                   "coarse_10level": {e: setting(RES / "runs", f"EA_T_eta{e}") for e in ["1e-2", "3e-2", "1e-1"]},
                   "baselines": base,
                   "search_n": len(fb.get("search", {}))}
    # exp 4: are the per-image choices informed? (edm_informed.py), seeds pooled per setting, collapsed seeds apart
    out["informed"] = {}
    for f, root in [("informed.json", RES / "runs"), ("informed_fine.json", RES / "runs_fine")]:
        inf = load(RES / f, {})
        out["informed"].setdefault("timing", inf.get("timing"))
        groups = {}
        for run, r in inf.items():
            if run != "timing":
                groups.setdefault(run.rsplit("_s", 1)[0], []).append((run, r))
        for name, rs in groups.items():
            med = np.median([r["nfe"]["stoch"] for _, r in rs])
            ok = [(run, r) for run, r in rs if r["nfe"]["stoch"] >= 0.75 * med]
            out["informed"][name] = {
                "n": len(ok), "n_collapsed": len(rs) - len(ok),
                "acc": {k: float(np.mean([r["acc"][k] for _, r in ok])) for k in ok[0][1]["acc"]},
                "nfe": float(np.mean([r["nfe"]["stoch"] for _, r in ok])),
                **{c: {"diff_pts": [r[c]["diff_pts"] for _, r in ok], "p_sign": [r[c]["p_sign"] for _, r in ok]}
                   for c in ["stoch_vs_shuf_class", "stoch_vs_shuf_all", "greedy_vs_stoch", "stoch_vs_fixed"]},
                "fixed_schedule": ok[0][1]["fixed_schedule"]}
    # exp 5: classifier swap (ViT reward, ResNet judge), against the fixed schedules scored the same way
    sb = load(RES / "swap_baselines.json", {})
    pts = {}
    for r in sb.values():
        pts[r["nfe"]] = max(pts.get(r["nfe"], 0), r["acc_eval"])
    out["swap"] = {"baselines": {n: pts[n] for n in sorted(pts)}}
    for e in ["3e-2", "1e-1"]:
        rs = runs(RES / "runs", f"ES_T_eta{e}")
        if rs:
            for r in rs:
                r["gain_acc"] = 100 * (r["acc_eval"] - hull(r["nfe"], pts=pts))
            out["swap"][e] = {"acc": float(np.mean([r["acc_eval"] for r in rs])),
                              "p_reward": float(np.mean([r["p_reward"] for r in rs])),
                              "nfe": float(np.mean([r["nfe"] for r in rs])),
                              "fid": float(np.mean([r["fid_sel5"] for r in rs])),
                              "gain_acc": [r["gain_acc"] for r in rs]}
    json.dump(out, open(RES / "followup.json", "w"), indent=2)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
