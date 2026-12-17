"""Build the midterm deck (pptx, native charts) from the result files.

  .venv/bin/python presentation/build_deck.py      -> presentation/RL-CTM_midterm.pptx
"""
import glob
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "presentation" / "RL-CTM_midterm.pptx"

# ---- theme -----------------------------------------------------------------
INK = RGBColor(0x14, 0x1B, 0x2D)       # deep navy: title slides, headings
INK2 = RGBColor(0x52, 0x51, 0x4E)      # secondary text
MUTED = RGBColor(0x8A, 0x89, 0x84)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xF1, 0xF4, 0xF9)      # card background
TINT_WARM = RGBColor(0xFD, 0xEE, 0xE7)
BLUE = RGBColor(0x2A, 0x78, 0xD6)      # primary series       (validated categorical slot 1)
ORANGE = RGBColor(0xEB, 0x68, 0x34)    # contrast / warning   (slot 2)
AQUA = RGBColor(0x1B, 0xAF, 0x7A)      # third series     (slot 3)
GRID = RGBColor(0xE3, 0xE2, 0xDE)
HEAD, BODY = "Cambria", "Calibri"
W, H = Inches(13.333), Inches(7.5)
M = Inches(0.6)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]
TOTAL = [0]


def text(slide, x, y, w, h, runs, size=16, color=INK2, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, spacing=6):
    """runs: str | list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(spacing)
        parts = p if isinstance(p, list) else [(p, {})]
        for t, o in parts:
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK2, gap=8):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(gap)
        parts = it if isinstance(it, list) else [(it, {})]
        r0 = para.add_run()
        r0.text = "•  "
        r0.font.size, r0.font.color.rgb, r0.font.name = Pt(size), BLUE, BODY
        for t, o in parts:
            r = para.add_run()
            r.text = t
            r.font.name = BODY
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.italic = o.get("italic", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def card(slide, x, y, w, h, fill=TINT, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def badge(slide, x, y, label, fill=BLUE, d=Inches(0.48), size=16):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(size), True, BODY, PAPER
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return s


def new_slide(title=None, kicker=None, dark=False):
    s = prs.slides.add_slide(BLANK)
    TOTAL[0] += 1
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = INK if dark else PAPER
    if title:
        if kicker:
            text(s, M, Inches(0.38), Inches(11), Inches(0.3), kicker.upper(), size=12, color=BLUE, bold=True,
                 name="Kicker")
        text(s, M, Inches(0.62), W - 2 * M, Inches(0.8), title, size=32, color=INK, font=HEAD, bold=True,
             name="Title")
    if not dark:
        text(s, W - M - Inches(3), H - Inches(0.42), Inches(3), Inches(0.25), f"CS585 · RL-CTM midterm · {TOTAL[0]}",
             size=10, color=MUTED, align=PP_ALIGN.RIGHT, name="Footer")
    return s


def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(path), x, y, w, h)
    if name:
        pic.name = name
    return pic


EQ_DIR = ROOT / "presentation" / "eq"


def pic_h(path, w):
    """Height (EMU) of an image placed at width w."""
    from PIL import Image
    a, b = Image.open(path).size
    return int(w * b / a)


def equation(slide, tex, x, y, size=22, color="#141B2D", name=None):
    """LaTeX-style math (matplotlib mathtext, Computer Modern) rendered to a PNG and placed at `size` pt."""
    import hashlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    EQ_DIR.mkdir(exist_ok=True)
    path = EQ_DIR / (hashlib.md5(f"{tex}|{color}".encode()).hexdigest()[:12] + ".png")
    if not path.exists():
        plt.rcParams["mathtext.fontset"] = "cm"
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, f"${tex}$", fontsize=40, color=color)
        fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
    wpx, hpx = Image.open(path).size
    k = size / 40 / 200  # rendered at 40 pt and 200 dpi
    return picture(slide, path, x, y, Inches(wpx * k), Inches(hpx * k), name=name or "Equation")


def eq_block(slide, x, y, w, label, tex, words, size=22, wh=0.6):
    """A labelled equation with its plain-language reading underneath; returns the y below it."""
    text(slide, x, y, w, Inches(0.3), label, size=13, color=BLUE, bold=True)
    pic = equation(slide, tex, x + Inches(0.1), y + Inches(0.36), size=size)
    yw = y + Inches(0.36) + pic.height + Inches(0.1)
    text(slide, x, yw, w, Inches(wh), [[("In words: ", {"bold": True, "color": INK}), (words, {})]], size=13)
    return yw + Inches(wh) + Inches(0.12)


def styled_table(slide, rows, colw, x, y, size=12, row_h=0.42, head_h=0.5, center_from=99):
    gt = slide.shapes.add_table(len(rows), len(rows[0]), x, y, sum(colw, Emu(0)), Inches(row_h) * len(rows))
    t = gt.table
    for j, w_ in enumerate(colw):
        t.columns[j].width = w_
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(head_h if i == 0 else row_h)
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(v)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if j >= center_from else PP_ALIGN.LEFT
                for rr in p.runs:
                    rr.font.size = Pt(size)
                    rr.font.name = BODY
                    rr.font.bold = i == 0 or (j == 0 and center_from == 99)
                    rr.font.color.rgb = PAPER if i == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = INK if i == 0 else (TINT if i % 2 == 0 else PAPER)
    return gt


def style_chart(chart, legend=True, size=12):
    chart.font.size = Pt(size)
    chart.font.name = BODY
    chart.font.color.rgb = INK2
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)


def axis_style(ax, title=None, gridlines=True, fmt=None, minv=None, maxv=None, size=12):
    ax.has_major_gridlines = gridlines
    if gridlines:
        ax.major_gridlines.format.line.color.rgb = GRID
        ax.major_gridlines.format.line.width = Pt(0.75)
    ax.format.line.color.rgb = GRID
    ax.tick_labels.font.size = Pt(size)
    ax.tick_labels.font.color.rgb = INK2
    if fmt:
        ax.tick_labels.number_format = fmt
        ax.tick_labels.number_format_is_linked = False
    if minv is not None:
        ax.minimum_scale = minv
    if maxv is not None:
        ax.maximum_scale = maxv
    if title:
        ax.has_title = True
        ax.axis_title.text_frame.text = title
        f = ax.axis_title.text_frame.paragraphs[0].runs[0].font
        f.size, f.bold, f.color.rgb, f.name = Pt(size), False, INK2, BODY


def color_series(series, rgb, marker=True, width=2.25):
    series.format.line.color.rgb = rgb
    series.format.line.width = Pt(width)
    series.smooth = False
    if marker:
        series.marker.style = XL_MARKER_STYLE.CIRCLE
        series.marker.size = 8
        series.marker.format.fill.solid()
        series.marker.format.fill.fore_color.rgb = rgb
        series.marker.format.line.color.rgb = PAPER
    else:
        series.marker.style = XL_MARKER_STYLE.NONE


# ---- data ------------------------------------------------------------------
def load_json(p, default=None):
    try:
        return json.load(open(p))
    except Exception:
        return default


sweep = load_json(RES / "teacher_sweep.json", [])
reli = load_json(RES / "reward_reliability.json", [])
METHODS = [("T", "Teacher (no RL)", "fixed Δt=4, ω=0"),
           ("S_T", "Steer only", "terminal"), ("S_D", "Steer only", "dense"),
           ("A_T", "Adaptive Δt", "terminal"), ("A_D", "Adaptive Δt", "dense"),
           ("AS_T", "Adaptive Δt + steer", "terminal"), ("AS_D", "Adaptive Δt + steer", "dense")]


def run_stats(name):
    rows = []
    for d in sorted(glob.glob(str(RES / "runs" / f"{name}_s*"))):
        f, g = load_json(Path(d) / "final_eval.json"), load_json(Path(d) / "fid.json", {})
        if f:
            rows.append({**f, **g})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return {"n": len(df), **{k: (df[k].mean(), df[k].std(ddof=0)) for k in df.columns if df[k].dtype != object}}


STATS = {k: run_stats(k) for k, _, _ in METHODS}


def fmt(st, key, digits=3, pct=False):
    if not st or key not in st:
        return "—"
    m, s = st[key]
    if pct:
        return f"{100 * m:.1f}" + (f" ± {100 * s:.1f}" if st["n"] > 1 else "")
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if st["n"] > 1 else "")


def m_(st, key):
    return st[key][0] if st and key in st else float("nan")


def curves(name, col):
    out = []
    for d in sorted(glob.glob(str(RES / "runs" / f"{name}_s*"))):
        p = Path(d) / "train_log.csv"
        if p.exists():
            df = pd.read_csv(p)
            if col in df:
                out.append(df[["epoch", col]].dropna())
    return out


RE = ROOT / "results_edm"


def run_stats_e(name):
    rows = []
    for d in sorted(glob.glob(str(RE / "runs" / f"{name}_s*"))):
        f, g = load_json(Path(d) / "final_eval.json"), load_json(Path(d) / "fid.json", {})
        if f:
            rows.append({**f, **g})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return {"n": len(df), **{k: (df[k].mean(), df[k].std(ddof=0)) for k in df.columns if df[k].dtype != object}}


def curves_e(name, col):
    out = []
    for d in sorted(glob.glob(str(RE / "runs" / f"{name}_s*"))):
        p = Path(d) / "train_log.csv"
        if p.exists():
            df = pd.read_csv(p)
            if col in df:
                out.append(df[["epoch", col]].dropna())
    return out


def pct(st, key="acc_eval"):
    return 100 * m_(st, key)


SCREEN = load_json(RE / "schedules_screen_cond.json", [])
FULLS = load_json(RE / "schedules_full_cond.json", [])
REL = load_json(RE / "reward_reliability_edm.json", {})
ETAS_E = [(e, lab) for e, lab in [("1.5e-1", "0.15"), ("1e-1", "0.1"), ("3e-2", "0.03"), ("1e-2", "0.01")]
          if glob.glob(str(RE / "runs" / f"EA_T_eta{e}_s*" / "final_eval.json"))]
E = {f"EA_{r}_eta{e}": run_stats_e(f"EA_{r}_eta{e}") for r in "TD" for e, _ in ETAS_E}
E.update({k: run_stats_e(k) for k in ["ET", "UT", "EG_T", "EG_D", "EAG_T_eta3e-2", "EAG_D_eta3e-2",
                                      "UAG_T_eta1e-2", "UAG_D_eta1e-2"]})


def best_fixed(n, key="acc_eval", rows=None):
    rn = [r for r in (rows if rows is not None else SCREEN) if r["nfe"] == n]
    return max(rn, key=lambda r: r[key]) if rn else None


def best_fixed_fid(n):
    rn = [r for r in FULLS if r["nfe"] == n]
    return min(rn, key=lambda r: r["fid_sel5"]) if rn else None


def sched(r):
    return "[" + ", ".join(str(v) for v in r["schedule"]) + "]"


def best_full(n, key="acc_eval"):
    """Best fixed schedule with n steps, measured on fresh samples (chosen on the screen, re-evaluated)."""
    rn = [r for r in FULLS if r["nfe"] == n]
    if not rn:
        return None
    return max(rn, key=lambda r: r[key]) if key == "acc_eval" else min(rn, key=lambda r: r[key])


def interp_best(nfe, key="acc_eval"):
    """Best value reachable by randomly mixing two fixed schedules at an average NFE: the upper concave hull of the
    best fixed accuracies (exact, since accuracy is linear in the mixture); for FID, the lower convex hull (an
    approximation, FID is not linear in the mixture)."""
    sign = 1 if key == "acc_eval" else -1
    pts = [(n, sign * best_full(n, key)[key]) for n in range(1, 11) if best_full(n, key)]
    best = float("-inf")
    for (n1, v1), (n2, v2) in itertools.combinations(pts, 2):
        if n1 <= nfe <= n2:
            best = max(best, v1 + (nfe - n1) / (n2 - n1) * (v2 - v1))
    best = max([best] + [v for n, v in pts if n == nfe])
    return sign * best if best > float("-inf") else float("nan")


def seed_rows(name):
    return [{**load_json(Path(d) / "final_eval.json"), **load_json(Path(d) / "fid.json", {})}
            for d in sorted(glob.glob(str(RE / "runs" / f"{name}_s*"))) if (Path(d) / "final_eval.json").exists()]


# ============================================================================
# 1. Title
# ============================================================================
s = new_slide(dark=True)
text(s, M, Inches(1.5), Inches(12), Inches(0.4), "CS585 DEEP GENERATIVE NETWORKS · MIDTERM PROGRESS", size=14,
     color=RGBColor(0x9D, 0xC0, 0xF0), bold=True)
text(s, M, Inches(2.05), Inches(11.8), Inches(1.9),
     "RL-CTM: Do dense process rewards help a few-step sampler decide where to step?", size=40, color=PAPER,
     font=HEAD, bold=True)
text(s, M, Inches(4.35), Inches(11.5), Inches(0.5),
     "A learned step-size controller on a pretrained EDM teacher, and what a small testbed taught us",
     size=18, color=RGBColor(0xCF, 0xD6, 0xE4))
text(s, M, Inches(5.7), Inches(11.5), Inches(0.9),
     ["Aylin Nekahdari · Mohammad Jalal Nematbakhsh · Maryam Pirzadeh · Mohammadshayan Shabani",
      "Bilkent University · Team 1"], size=15, color=RGBColor(0xCF, 0xD6, 0xE4), spacing=4)

# ============================================================================
# Background 1. Diffusion models
# ============================================================================
XR = Inches(8.25)            # right text column of the background slides
WR = W - M - XR
s = new_slide("Diffusion: learn to remove noise, then reverse it", "Background · 1 · Diffusion models")
fn = RE / "fig_story_noise.png"
picture(s, fn, M, Inches(1.5), w=Inches(7.3), name="Noise strip")
y_ = Inches(1.5) + pic_h(fn, Inches(7.3)) + Inches(0.2)
sch = picture(s, RE / "fig_story_diffusion.png", M, y_, h=Inches(6.95) - y_, name="Diffusion schematic")
card(s, M + sch.width + Inches(0.25), y_ + Inches(0.3), Inches(7.3) - sch.width - Inches(0.25), Inches(1.75),
     fill=TINT_WARM)
text(s, M + sch.width + Inches(0.45), y_ + Inches(0.42), Inches(7.3) - sch.width - Inches(0.65), Inches(1.5),
     [[("The catch: ", {"bold": True, "color": INK}),
       ("solving the ODE accurately takes many network calls. EDM uses 35 on CIFAR-10; the original DDPM used "
        "1,000.", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
y = eq_block(s, XR, Inches(1.5), WR, "Noising (how training data is made)",
             r"x_\sigma = x_0 + \sigma\,\epsilon,\qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})",
             "take a training image x₀ and add Gaussian noise of strength σ; at σ = 80 it is pure noise.")
y = eq_block(s, XR, y, WR, "Training the denoiser",
             r"\min_\theta\ \mathbb{E}\,\Vert D_\theta(x_\sigma;\sigma) - x_0\Vert^2",
             "the network D_θ learns to guess the clean image from a noisy one. We call its guess x̂₀.")
eq_block(s, XR, y, WR, "Sampling: the probability-flow ODE",
         r"\dfrac{dx}{d\sigma} = \dfrac{x - D_\theta(x;\sigma)}{\sigma}",
         "start from pure noise and follow this direction down to σ = 0. Every evaluation of D_θ is one "
         "network call (NFE).", wh=0.8)

# ============================================================================
# Background 2. The cost of speed
# ============================================================================
s = new_slide("Fewer calls means bigger jumps, and big jumps blur", "Background · 2 · The cost of speed")
fn = RE / "fig_story_nfe.png"
pic = picture(s, fn, M, Inches(1.45), h=Inches(5.5), name="NFE strip")
X2 = M + pic.width + Inches(0.45)
y = eq_block(s, X2, Inches(1.5), W - M - X2, "One sampler step: jump from σ to a lower σ′",
             r"x_{\sigma'} = \hat{x}_0 + \dfrac{\sigma'}{\sigma}\,(x_\sigma - \hat{x}_0),\qquad "
             r"\hat{x}_0 = D_\theta(x_\sigma;\sigma)",
             "guess the clean image, then move toward it, keeping the fraction σ′/σ of the current noise. "
             "Jumping straight to σ′ = 0 returns the guess x̂₀ itself.", wh=0.85)
bullets(s, X2, y + Inches(0.1), W - M - X2, Inches(6.9) - y, [
    [("Left: ", {"bold": True, "color": INK}),
     ("the same starting noise, EDM with the best fixed schedule for each budget. % = how often a held-out "
      "classifier finds the target class.", {})],
    [("With 1 call ", {"bold": True, "color": INK}),
     ("the guess is the average of every image that fits the noise: a blur.", {})],
    [("Two ways out: ", {"bold": True, "color": BLUE}),
     ("a network that can jump far accurately (consistency models, CTM), and choosing the jumps well "
      "(this project).", {})]], size=14)

# ============================================================================
# Background 3. Consistency models
# ============================================================================
s = new_slide("Consistency models: one call from any point to the data",
              "Background · 3 · Consistency models (Song et al., 2023)")
XC = Inches(6.55)
pic = picture(s, RE / "fig_story_cm.png", M, Inches(1.6), w=Inches(5.6), name="CM schematic")
yc = Inches(1.6) + pic.height + Inches(0.15)
card(s, M, yc, Inches(5.6), Inches(6.95) - yc, fill=TINT_WARM)
text(s, M + Inches(0.25), yc + Inches(0.1), Inches(5.1), Inches(6.95) - yc - Inches(0.2),
     [[("What is missing: ", {"bold": True, "color": INK}),
       ("re-noising throws the path away, so extra steps help little and errors add up. The model cannot stop at "
        "an intermediate noise level, so there is no step to choose.", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
y = eq_block(s, XC, Inches(1.5), W - M - XC, "Self-consistency",
             r"f_\theta(x_\sigma, \sigma) = f_\theta(x_{\sigma'}, \sigma')\quad \mathrm{on\ one\ ODE\ path}",
             "every point of the same path maps to the same clean image (and f_θ(x₀, 0) = x₀), so one call from "
             "pure noise is enough. "
             "Trained by distilling a diffusion model, or from scratch.", size=20, wh=0.85)
eq_block(s, XC, y, W - M - XC, "More than one step",
         r"\hat{x}_0 = f_\theta(x, \sigma),\qquad x \leftarrow \hat{x}_0 + \sigma'\,z,\quad z \sim \mathcal{N}(0, \mathbf{I})",
         "denoise all the way, add fresh noise at a lower level σ′, and denoise again.", size=20)

# ============================================================================
# Background 4. Consistency trajectory models
# ============================================================================
s = new_slide("CTM: one network that jumps from any time t to any s < t",
              "Background · 4 · Consistency trajectory models (Kim et al., 2024)")
pic = picture(s, RE / "fig_story_ctm.png", M, Inches(1.6), w=Inches(5.6), name="CTM schematic")
yc = Inches(1.6) + pic.height + Inches(0.15)
card(s, M, yc, Inches(5.6), Inches(6.95) - yc, fill=RGBColor(0xE4, 0xEE, 0xFB))
text(s, M + Inches(0.25), yc + Inches(0.1), Inches(5.1), Inches(6.95) - yc - Inches(0.2),
     [[("Why it matters for us: ", {"bold": True, "color": BLUE}),
       ("every state comes with a cheap, sharp guess of the final image, x̂₀ = G(x_t, t, 0), and the sampler "
        "has real decisions: how far to jump (s) and how much to re-noise (γ).", {})]], size=14,
     anchor=MSO_ANCHOR.MIDDLE)
y = eq_block(s, XC, Inches(1.5), W - M - XC, "The jump",
             r"G_\theta(x_t, t, s) \approx x_s\quad \mathrm{(the\ ODE\ solution\ from\ }t\mathrm{\ to\ }s\mathrm{)}",
             "one call lands anywhere earlier on the path.", size=20, wh=0.35)
y = eq_block(s, XC, y, W - M - XC, "Two special cases",
             r"s = 0:\ \ \hat{x}_0 = G_\theta(x_t, t, 0)\qquad s \to t:\ \ \mathrm{diffusion\ step}",
             "jumping to the end is a consistency model; a tiny jump is an ordinary diffusion step. CTM covers "
             "both and everything in between.", size=20, wh=0.6)
eq_block(s, XC, y, W - M - XC, "γ-sampling: CTM's stochasticity knob",
         r"x_s = G_\theta\left(x_t,\ t,\ \sqrt{1-\gamma^2}\,s\right) + \gamma\, s\, z",
         "γ = 0 follows the ODE exactly; γ = 1 is consistency-model re-noising; values in between mix the two.",
         size=20, wh=0.6)


# ============================================================================
# 6. No-RL: the schedule matters
# ============================================================================
s = new_slide("With 3 calls, where you step decides the quality", f"Motivation · all {len(SCREEN)} fixed schedules on EDM, no RL")
if SCREEN:
    cd = XyChartData()
    se = cd.add_series("Every fixed schedule (Δt from {1, 2, 4, 8, 10}; the last jump to σ = 0 may be any size)")
    for r in SCREEN:
        se.add_data_point(r["nfe"], 100 * r["acc_eval"])
    se = cd.add_series("Best fixed schedule per NFE")
    for n in range(1, 11):
        b = best_fixed(n)
        if b:
            se.add_data_point(n, 100 * b["acc_eval"])
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, M, Inches(1.55), Inches(7.2), Inches(5.0), cd)
    ch = gf.chart
    style_chart(ch, size=11)
    color_series(ch.series[0], MUTED)
    ch.series[0].format.line.fill.background()
    ch.series[0].marker.size = 6
    color_series(ch.series[1], INK, width=1.5)
    axis_style(ch.value_axis, "held-out ViT accuracy on the target class, %", fmt="0", minv=0, maxv=100, size=11)
    axis_style(ch.category_axis, "NFE (network calls per image)", gridlines=False, minv=0, maxv=11, fmt="0", size=11)
    n3 = [r for r in SCREEN if r["nfe"] == 3]
    lo3, hi3 = min(n3, key=lambda r: r["acc_eval"]), max(n3, key=lambda r: r["acc_eval"])
    b10 = best_fixed(10)
    text(s, Inches(8.2), Inches(1.65), Inches(4.5), Inches(5.0),
         [[(f"{100 * lo3['acc_eval']:.0f} → {100 * hi3['acc_eval']:.0f}%", {"size": 34, "bold": True, "color": BLUE,
                                                                         "font": HEAD})],
          [(f"held-out accuracy across the {len(n3)} 3-step schedules: {sched(lo3)} vs {sched(hi3)}. Same model, same "
            "budget.", {"color": INK})],
          [(f"10 steps reach {100 * b10['acc_eval']:.0f}%.", {})],
          [("Conditional EDM: ", {"bold": True, "color": INK}),
           ("the label is the target class, so the reward is aligned with real quality; accuracy now measures "
            "how good a few-step sample is, not luck.", {})],
          [("Room for a controller: ", {"bold": True, "color": BLUE}),
           ("which steps to spend matters most at 2–5 NFE.", {})]], size=14, spacing=10)

# ============================================================================
# Background 5. Who chooses the steps? RL for generative models, and our idea
# ============================================================================
s = new_slide("Who picks the steps? A fixed rule, or a learned policy",
              "Background · 5 · Where RL comes in")
cards3 = [("Fixed schedules", "EDM's ρ-schedule, or one schedule tuned for a model (Watson et al., 2021; Align Your "
                              "Steps, 2024). The same steps for every image and every target."),
          ("RL tunes the weights", "DDPO and DPOK treat denoising as an MDP and update the network's weights "
                                          "with policy gradients from a reward on the final image."),
          ("Process rewards", "Score every intermediate step, not only the result (process supervision for LLM "
                              "reasoning, Lightman et al., 2024). Potential-based shaping keeps the optimum "
                              "(Ng et al., 1999).")]
cw3 = (W - 2 * M - Inches(0.6)) / 3
for i, (h, d) in enumerate(cards3):
    x = M + i * (cw3 + Inches(0.3))
    card(s, x, Inches(1.55), cw3, Inches(2.4))
    badge(s, x + Inches(0.25), Inches(1.75), str(i + 1), fill=MUTED, d=Inches(0.42), size=14)
    text(s, x + Inches(0.8), Inches(1.78), cw3 - Inches(0.95), Inches(0.4), h, size=17, color=INK, font=HEAD,
         bold=True)
    text(s, x + Inches(0.25), Inches(2.35), cw3 - Inches(0.5), Inches(1.55), d, size=13)
card(s, M, Inches(4.2), Inches(7.55), Inches(2.75), fill=RGBColor(0xE4, 0xEE, 0xFB))
text(s, M + Inches(0.3), Inches(4.35), Inches(7.0), Inches(2.5),
     [[("This project: RL-CTM", {"bold": True, "color": BLUE, "size": 19, "font": HEAD})],
      [("Keep the generator fixed. Learn a small policy that picks every jump (and γ), rewarded at every step by "
        "how good the current guess x̂₀ looks to a classifier, minus a price per network call.", {"color": INK})],
      [("We ask: is that per-step reward reliable? Does it help learning? Does a learned schedule beat the best "
        "fixed one? Does RL game the reward?", {})]], size=14, spacing=8)
picture(s, RE / "fig_story_rl.png", M + Inches(7.8), Inches(4.15), h=Inches(2.8), name="RL schematic")

# ============================================================================
# Method 1. Sampling as an MDP
# ============================================================================
s = new_slide("Sampling as a Markov decision process", "Our method · 1 · Formulation")
XL, WL = M, Inches(5.85)
XM = Inches(6.85)
WM = W - M - XM
y = eq_block(s, XL, Inches(1.5), WL, "State",
             r"s_k = (x_k,\ \sigma_k,\ c)",
             "the current noisy image, its noise level and the target class c. The policy sees pooled U-Net "
             "features of x_k.", wh=0.6)
y = eq_block(s, XL, y, WL, "Action",
             r"a_k = (\Delta t_k,\ \gamma_k),\qquad \Delta t_k \in \{1, 2, 4, 8, 10\}",
             "how many of the 10 noise levels to skip next, and (optionally) how much to re-noise.", wh=0.6)
eq_block(s, XL, y, WL, "Transition",
         r"x_{k+1} = G_\theta(x_k,\ \sigma_k,\ \sigma_{k+1})",
         "one network call. The episode ends at σ = 0 after K calls, so K is the NFE.", wh=0.6)
y = eq_block(s, XM, Inches(1.5), WM, "Terminal reward (the usual choice)",
             r"R = Q(x_K) - \eta\,K",
             "Q = a classifier's probability of the target class on the final image; η = the price of one "
             "network call.", wh=0.6)
y = eq_block(s, XM, y, WM, "Dense process reward (our proposal)",
             r"r_k = Q\left(\hat{x}_0(s_{k+1})\right) - Q\left(\hat{x}_0(s_k)\right) - \eta",
             "pay every step by how much it improved the score of the current guess x̂₀.", wh=0.6)
card(s, XM, y + Inches(0.05), WM, Inches(0.95))
text(s, XM + Inches(0.25), y + Inches(0.12), WM - Inches(0.5), Inches(0.8),
     [[("Training: ", {"bold": True, "color": INK}),
       ("PPO with GAE, no discount. Policy and value nets are small MLPs; the generator stays frozen.", {})]],
     size=13, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================================
# Method 2. Why the dense reward is safe, and the research questions
# ============================================================================
s = new_slide("A dense reward changes how we learn, not what is best", "Our method · 2 · Reward shaping and RQs")
card(s, M, Inches(1.55), Inches(6.2), Inches(4.6))
y = eq_block(s, M + Inches(0.3), Inches(1.75), Inches(5.6), "Add the dense rewards along one path",
             r"\sum_{k=0}^{K-1} r_k = Q(x_K) - Q\left(\hat{x}_0(s_0)\right) - \eta\,K",
             "the Q terms cancel in pairs. What is left is the terminal reward minus the score of the start, and "
             "no action can change the start.", wh=0.85)
text(s, M + Inches(0.3), y + Inches(0.05), Inches(5.6), Inches(6.85) - y,
     [[("So: ", {"bold": True, "color": BLUE}),
       ("the same best policy as the terminal reward (potential-based shaping, Ng et al., 1999).", {"color": INK})],
      [("The dense reward can only change how fast and how stably PPO learns, through credit assignment and "
        "variance, and only if Q(x̂₀) already says something early in sampling.", {})]], size=14, spacing=8)
rq = [("RQ1", "Reliability", "Does Q(x̂₀) at step k predict the final image? From which noise level?"),
      ("RQ2", "Dense vs terminal", "Same budget: faster or more stable learning, or better final quality?"),
      ("RQ3", "Adaptive schedule", "At equal NFE, does a learned schedule beat the fixed schedules?"),
      ("RQ4", "Reward hacking", "High Q with worse held-out score or FID? When does it happen?")]
for i, (k, h, d) in enumerate(rq):
    y = Inches(1.6) + i * Inches(1.3)
    badge(s, Inches(7.25), y + Inches(0.05), k, d=Inches(0.62), size=13)
    text(s, Inches(8.05), y, Inches(4.7), Inches(0.35), h, size=17, color=INK, font=HEAD, bold=True)
    text(s, Inches(8.05), y + Inches(0.38), Inches(4.7), Inches(0.8), d, size=14)


# ============================================================================
# 4. Setup
# ============================================================================
s = new_slide("Setup: a PPO step-size controller on pretrained EDM", "Our method · 3 · Setup")
if (RE / "fig_trajectory_edm.png").exists():
    picture(s, RE / "fig_trajectory_edm.png", M, Inches(1.65), w=Inches(5.3), name="Trajectory figure")
text(s, M, Inches(5.75), Inches(5.3), Inches(0.6),
     "One 3-step path (Δt = 2, 4, 4) of the conditional EDM model: the state x and its clean estimate x̂₀.",
     size=12, color=MUTED)
parts = [("Generator", "EDM CIFAR-10 (Karras et al. 2022; 56M params), the teacher CTM distils. Jump "
                       "G(x_t, t, s) = x̂₀ + (σ_s/σ_t)(x_t − x̂₀) on 10 Karras levels, σ = 80 → 0"),
         ("Actions", "step size Δt ∈ {1, 2, 4, 8, 10} levels, and/or CTM's stochasticity γ ∈ [0, 1] (re-noising)"),
         ("Task + reward", "target class (one of 5) given as the label; Q = ResNet-18 P(target); dense ΔQ(x̂₀) or "
                           "terminal Q, minus η per NFE"),
         ("RL", "PPO + GAE (γ = 1), finished steps masked; policy/value MLPs on pooled 8×8 U-Net features"),
         ("Evaluation", "held-out ViT-B/16 judge (never trained on), FID-5k / precision / recall vs the 5 "
                        f"classes; all {len(SCREEN)} fixed schedules the controller can reach as baselines"),
         ("Protocol", "150 PPO epochs × 512 trajectories, 3 seeds per configuration, two RTX 2080 Ti")]
for i, (h, d) in enumerate(parts):
    y = Inches(1.6) + i * Inches(0.78)
    badge(s, Inches(6.35), y + Inches(0.04), str(i + 1), d=Inches(0.42), size=14)
    text(s, Inches(6.95), y, Inches(5.8), Inches(0.3), h, size=16, color=INK, font=HEAD, bold=True)
    text(s, Inches(6.95), y + Inches(0.3), Inches(5.8), Inches(0.45), d, size=12)
card(s, Inches(6.35), Inches(6.35), W - M - Inches(6.35), Inches(0.6), fill=TINT)
text(s, Inches(6.55), Inches(6.4), W - M - Inches(6.75), Inches(0.5),
     [[("Also: ", {"bold": True, "color": INK}),
       ("our first testbed (small ε-U-Net, unconditional) with the same PPO code, used for RQ1 and RQ4.", {})]],
     size=12, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================================
# 5. RQ1 reliability
# ============================================================================
s = new_slide("RQ1: EDM's x̂₀ is blind early on; an ODE end point is not", "Result 1 · Reward reliability")
if REL.get("cond"):
    pts = [r for r in REL["cond"] if r["sigma"] > 0.001]
    old = {round(r["sigma"], 2): r for r in reli}
    cd = CategoryChartData()
    cd.categories = [f"{r['sigma']:.2g}" for r in pts]
    cd.add_series("ODE end point from x_t (what a CTM's G(x_t, t, 0) gives)", [r["ode_agreement"] for r in pts])
    cd.add_series("EDM denoiser x̂₀ = D(x_t, σ), conditional", [r["agreement"] for r in pts])
    cd.add_series("EDM denoiser x̂₀, unconditional", [r["agreement"] for r in REL["uncond"] if r["sigma"] > 0.001])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, M, Inches(1.55), Inches(7.7), Inches(5.0), cd)
    ch = gf.chart
    style_chart(ch, size=11)
    for ser, c in zip(ch.series, [BLUE, ORANGE, MUTED]):
        color_series(ser, c)
    axis_style(ch.value_axis, "class of estimate = class of final image", fmt="0.0", minv=0, maxv=1, size=11)
    axis_style(ch.category_axis, "noise level σ of the state (sampling runs left → right)", gridlines=False,
               size=11)
    c0, u0 = REL["cond"][0], REL["uncond"][0]
    k15 = next(r for r in REL["cond"] if r["sigma"] < 2)
    text(s, Inches(8.65), Inches(1.65), Inches(4.1), Inches(5.0),
         [[("Setup: ", {"bold": True, "color": INK}),
           ("1,000 ten-step paths per model, no RL. At every state, score two clean estimates with the reward "
            "classifier and compare with the final image.", {})],
          [("Denoiser x̂₀ (our dense reward): ", {"bold": True, "color": INK}),
           (f"a blurry average at large σ. Agreement {100 * u0['agreement']:.0f}% (uncond.) and "
            f"{100 * c0['agreement']:.0f}% (cond.) at σ = 80; reaches {100 * k15['agreement']:.0f}% only at "
            f"σ ≈ {k15['sigma']:.1f}. Same picture on our small testbed.", {})],
          [("ODE end point: ", {"bold": True, "color": INK}),
           (f"{100 * c0['ode_agreement']:.0f}% (cond.) and {100 * u0['ode_agreement']:.0f}% (uncond.) already at "
            "σ = 80; a lower bound, since the final image comes from a coarser 10-step path.", {})],
          [("Implication: ", {"bold": True, "color": BLUE}),
           ("dense rewards are only informative early with a CTM-style x̂₀. That is the case for CTM, and our "
            "next experiment.", {})]], size=14, spacing=10)

# ============================================================================
# 7. RQ3: learned vs fixed
# ============================================================================
s = new_slide("RQ3: learned schedules match the best fixed ones", "Result 2 · Learned vs fixed")
for ci, (key, scale, ytitle, mn, mx) in enumerate([
        ("acc_eval", 100, "held-out ViT accuracy, %", 20, 100),
        ("fid_sel5", 1, "FID-5k vs the 5 classes (log scale, lower is better)", 20, 400)]):
    runs = {}
    for r, lab in [("T", "Learned Δt · terminal (one dot per run)"), ("D", "Learned Δt · dense (one dot per run)")]:
        runs[lab] = [(row["nfe"], row[key] * scale) for e, _ in ETAS_E for row in seed_rows(f"EA_{r}_eta{e}")
                     if key in row]
    fixed = [(n, best_full(n, key)[key] * scale) for n in range(1, 11) if best_full(n, key)]
    mix = [(n, interp_best(n, key) * scale) for n in range(1, 11) if best_full(n, key)]
    # LibreOffice drops a series that is shorter than an earlier one, so add the series longest first
    order = sorted([(lab, pts, ORANGE if "terminal" in lab else BLUE, "dots") for lab, pts in runs.items()] +
                   [("Best fixed schedule per NFE", fixed, MUTED, "dots"),
                    ("Best mix of two fixed schedules", mix, MUTED, "line")], key=lambda t: -len(t[1]))
    cd = XyChartData()
    for lab, pts, _, _ in order:
        se = cd.add_series(lab)
        for xv, yv in pts:
            se.add_data_point(xv, yv)
    x = M + ci * Inches(6.15)
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, x, Inches(1.5), Inches(5.95), Inches(3.95), cd)
    ch = gf.chart
    style_chart(ch, size=11)
    for ser, (_, _, col, kind) in zip(ch.series, order):
        if kind == "dots":
            color_series(ser, col)
            ser.format.line.fill.background()
            ser.marker.size = 7 if col != MUTED else 6
        else:
            color_series(ser, col, marker=False, width=1.5)
    axis_style(ch.value_axis, ytitle, fmt="0", minv=mn, maxv=mx, size=11)
    if key == "fid_sel5":
        from pptx.oxml.ns import qn
        scaling = ch.value_axis._element.find(qn("c:scaling"))
        scaling.insert(0, scaling.makeelement(qn("c:logBase"), {"val": "10"}))
    axis_style(ch.category_axis, "NFE (network calls per image)", gridlines=False, minv=0, maxv=11, fmt="0", size=11)
eta_txt = ", ".join(lab for _, lab in ETAS_E)
text(s, M, Inches(5.5), W - 2 * M, Inches(0.3),
     f"Dots: every learned-Δt run (3 seeds × η ∈ {{{eta_txt}}}). Grey dots: best fixed schedule per NFE, "
     "re-measured on fresh samples; grey line: best random mix of two of them.", size=11, color=MUTED)
RQ3_SLIDE = s

# ============================================================================
# 8. Ablation table
# ============================================================================
s = new_slide("RQ2 / RQ3: action space × reward type", "Result 3 · Ablation (3 seeds, mean ± sd)")
ROWS_E = [("ET", "Fixed schedule (no RL)", "Δt = 4, 4, 2"),
          ("EG_T", "Stochasticity γ only", "terminal"), ("EG_D", "Stochasticity γ only", "dense"),
          ("EA_T_eta3e-2", "Learned Δt", "terminal"), ("EA_D_eta3e-2", "Learned Δt", "dense"),
          ("EAG_T_eta3e-2", "Learned Δt + γ", "terminal"), ("EAG_D_eta3e-2", "Learned Δt + γ", "dense")]
hdr = ["Action", "Reward", "P(target)\nreward clf", "Accuracy %\nheld-out ViT", "NFE", "FID-5k\n(5 classes)",
       "Precision"]
tbl_rows = [hdr]
for k, a, r in ROWS_E:
    st = E.get(k)
    tbl_rows.append([a, r, fmt(st, "p_reward"), fmt(st, "acc_eval", pct=True), fmt(st, "nfe", 2),
                     fmt(st, "fid_sel5", 1), fmt(st, "precision_sel5", 2)])
nr, nc = len(tbl_rows), len(hdr)
colw = [Inches(x) for x in [2.75, 1.4, 1.7, 1.95, 1.25, 1.6, 1.25]]
gt = s.shapes.add_table(nr, nc, M, Inches(1.6), sum(colw, Emu(0)), Inches(0.42) * nr)
t = gt.table
for j, w_ in enumerate(colw):
    t.columns[j].width = w_
for i, row in enumerate(tbl_rows):
    t.rows[i].height = Inches(0.62 if i == 0 else 0.44)
    for j, v in enumerate(row):
        cell = t.cell(i, j)
        cell.text = str(v)
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j < 2 else PP_ALIGN.CENTER
            for rr in p.runs:
                rr.font.size = Pt(12 if i == 0 else 13)
                rr.font.name = BODY
                rr.font.bold = i == 0
                rr.font.color.rgb = PAPER if i == 0 else INK
        cell.fill.solid()
        cell.fill.fore_color.rgb = INK if i == 0 else (TINT if i % 2 == 0 else PAPER)
TABLE_SLIDE = s

# ============================================================================
# 9. Dense vs terminal
# ============================================================================
s = new_slide("RQ2: dense vs terminal reward on the EDM controller", "Result 4 · Learning curves")
VAR_E = load_json(RE / "variance.json", {})
for pi, (base, lab) in enumerate([("EA_{}_eta3e-2", "Learned Δt, η = 0.03"), ("EA_{}_eta1e-1", "Learned Δt, η = 0.1")]):
    series = {}
    for rew, rl in [("T", "terminal"), ("D", "dense")]:
        cs = [c for c in curves_e(base.format(rew), "train_p_final") if len(c) >= 150]
        if cs:
            arr = np.stack([c["train_p_final"].values[:150] for c in cs])
            series[rl] = (pd.Series(arr.mean(0)).rolling(5, min_periods=1).mean().values, len(cs))
    if not series:
        continue
    cd = XyChartData()
    for rl in ["terminal", "dense"]:
        if rl in series:
            se = cd.add_series(f"{rl} (n={series[rl][1]})")
            for ep, v in enumerate(series[rl][0], 1):
                se.add_data_point(ep, v)
    x = M + pi * Inches(6.15)
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, x, Inches(1.95), Inches(5.95), Inches(3.6), cd)
    ch = gf.chart
    style_chart(ch)
    for ser, c in zip(ch.series, [ORANGE, BLUE]):
        color_series(ser, c, marker=False)
    axis_style(ch.value_axis, "train P(target), seed mean, 5-ep avg", fmt="0.0", minv=0.2, maxv=0.9)
    axis_style(ch.category_axis, "PPO epoch", gridlines=False, minv=0, maxv=150, fmt="0")
    ch.category_axis.major_unit = 25
    text(s, x, Inches(1.55), Inches(5.9), Inches(0.4), lab, size=18, color=INK, font=HEAD, bold=True)
CURVE_SLIDE = s

# ---- examples (experiments/edm_examples.py) ----
EX = json.load(open(RE / "examples.json")) if (RE / "examples.json").exists() else None
if EX:
    lj = EX["by_last_jump"]
    short = [v for k, v in lj.items() if int(k) < 4]
    ex_fix_short, ex_brk_short = sum(v["fixes"] for v in short), sum(v["breaks"] for v in short)
    stl = EX["stalled"]
    other_acc = [v for c, v in stl["acc_by_class"].items() if c != "frog"]
    uh = EX["uncond_hacked"]

# ============================================================================
# 11. Examples: same noise, fixed vs learned
# ============================================================================
if EX:
    s = new_slide("Same noise, two samplers: where RL helps and hurts", "Examples · Success and failure")
    picture(s, RE / "fig_examples_pairs.png", M, Inches(1.5), w=W - 2 * M, name="Pairs figure")
    text(s, M, Inches(4.15), W - 2 * M, Inches(0.4),
         f"Each column starts from the same noise. Top: best 4-call fixed schedule 4·1·1·4. Bottom: learned "
         f"controller (terminal reward, η = 0.1, {EX['nfe_learned']:.1f} calls on average). Label = held-out ViT's "
         "class (green = target), then the learned steps.", size=12, color=MUTED)
    bullets(s, M, Inches(4.75), W - 2 * M, Inches(2.2), [
        [(f"Net effect on {EX['n']} images: ", {"bold": True, "color": INK}),
         (f"RL fixes {EX['learned_fixes']}, breaks {EX['learned_breaks']}: {100 * EX['acc_fixed']:.1f} → "
          f"{100 * EX['acc_learned']:.1f}% for {EX['nfe_learned'] - 4:.2f} more calls per image. On 2,500 other "
          "images the same run is only +0.4 points, not significant (Result 7).", {})],
        [("Where the gain comes from: ", {"bold": True, "color": INK}),
         (f"{ex_fix_short} of the {EX['learned_fixes']} fixes (and {ex_brk_short} of the {EX['learned_breaks']} "
          "breaks) are paths whose last jump is shorter (2–3 levels instead of 4, e.g. 4·2·1·3). The big final jump "
          "of the fixed path leaves blur that the judge misreads.", {})],
        [("Both fail: ", {"bold": True, "color": INK}),
         (f"{EX['both_wrong']} images look the same under both schedules. The object is set after the first jump, "
          "so no later step size can change its class.", {})]], size=15)

# ============================================================================
# 12. Examples: inside a learned rollout
# ============================================================================
if EX:
    s = new_slide("Inside a learned rollout", "Examples · Interpretation")
    picture(s, RE / "fig_examples_traj.png", M, Inches(1.55), w=Inches(7.6), name="Rollout figure")
    text(s, M, Inches(6.05), Inches(7.6), Inches(0.6),
         "Each column: the clean estimate x̂₀ before a network call, the step the policy chose there, and the reward "
         "classifier's P(target). Same learned controller as on the previous slide.", size=12, color=MUTED)
    bullets(s, Inches(8.55), Inches(1.6), W - M - Inches(8.55), Inches(5.2), [
        [("σ = 80: ", {"bold": True, "color": INK}),
         ("x̂₀ is a grey blur and P(target) is near 0: the dense reward has nothing to say at the first step "
          "(RQ1 in one picture).", {})],
        [("After the first big jump ", {"bold": True, "color": INK}),
         ("(Δt = 4, to σ ≈ 4) the object and layout are visible. The policy then takes small steps, where the "
          "details form.", {})],
        [("Row 2 ", {"bold": True, "color": INK}),
         (f"is clear by σ = 1.5 and finishes in one jump: 3 calls instead of 5. Schedules vary per image "
          f"({EX['distinct_schedules']} different ones in these {EX['n']} samples), but within a class mostly by "
          "chance (Result 7).", {})],
        [("Row 3 fails: ", {"bold": True, "color": INK}),
         ("at σ ≈ 4 the layout is already a ship on water. Later steps sharpen it but cannot change the class.", {})]],
        size=15)

# ============================================================================
# 13. Examples: failure modes
# ============================================================================
if EX:
    s = new_slide("How it fails: collapse, judge disagreement, reward hacking", "Examples · Failure modes")
    picture(s, RE / "fig_examples_fail.png", M, Inches(1.5), w=W - 2 * M, name="Failure figure")
    bullets(s, M, Inches(4.6), W - 2 * M, Inches(2.4), [
        [("Collapse (left, same noise, two seeds of one setting): ", {"bold": True, "color": INK}),
         (f"the collapsed seed jumps straight to σ = 0 for every frog (1 call, {100 * stl['acc_by_class']['frog']:.0f}% "
          f"frog accuracy) and uses 4·2·4 for the other classes ({100 * min(other_acc):.0f}–{100 * max(other_acc):.0f}%). "
          "A local optimum of the step cost, seen only with the dense reward.", {})],
        [("Judge vs reward (middle): ", {"bold": True, "color": INK}),
         (f"on the conditional model only {EX['reward_confident_judge_wrong']} of {EX['n']} samples get reward > 0.9 "
          "while the judge disagrees, and some of those look like judge errors. Here the reward is aligned.", {})],
        [("Reward hacking (right, unconditional): ", {"bold": True, "color": INK}),
         (f"the controller stops after 1–2 calls and returns grey blobs. The ResNet still gives them up to "
          f"{uh['p_reward_max']:.2f} for the target class (mean {uh['p_reward']:.2f}, more than real 3-step samples), "
          f"while the judge is right on {100 * uh['acc_judge']:.0f}%.", {})]], size=14)

# ============================================================================
# 11. RQ4: when does the controller hack the reward?
# ============================================================================
s = new_slide("RQ4: a misaligned reward gets hacked", "Result 5 · Reward hacking")
H_ROWS = [("Small ε-U-Net, uncond.", "fixed Δt = 4, 4, 2 (no RL)", STATS.get("T"), "fid_all10"),
          ("Small ε-U-Net, uncond.", "RL Δt + steer, dense, η = 0.01", STATS.get("AS_D"), "fid_all10"),
          ("EDM, unconditional", "fixed Δt = 4, 4, 2 (no RL)", E.get("UT"), "fid_all10"),
          ("EDM, unconditional", "RL Δt + γ, dense, η = 0.01", E.get("UAG_D_eta1e-2"), "fid_all10"),
          ("EDM, unconditional", "RL Δt + γ, terminal, η = 0.01", E.get("UAG_T_eta1e-2"), "fid_all10"),
          ("EDM, conditional", "fixed Δt = 4, 4, 2 (no RL)", E.get("ET"), "fid_sel5"),
          ("EDM, conditional", "RL Δt, dense, η = 0.03", E.get("EA_D_eta3e-2"), "fid_sel5")]
hdr = ["Generator", "Sampler", "P(target)\nreward clf", "Accuracy %\nheld-out ViT", "NFE", "FID-5k"]
tbl_rows = [hdr] + [[g, sm, fmt(st, "p_reward"), fmt(st, "acc_eval", pct=True), fmt(st, "nfe", 2),
                     fmt(st, fk, 0)] for g, sm, st, fk in H_ROWS]
colw = [Inches(x) for x in [2.6, 3.4, 1.6, 1.85, 1.2, 1.35]]
gt = s.shapes.add_table(len(tbl_rows), len(hdr), M, Inches(1.6), sum(colw, Emu(0)), Inches(0.42) * len(tbl_rows))
t = gt.table
for j, w_ in enumerate(colw):
    t.columns[j].width = w_
for i, row in enumerate(tbl_rows):
    t.rows[i].height = Inches(0.62 if i == 0 else 0.44)
    for j, v in enumerate(row):
        cell = t.cell(i, j)
        cell.text = str(v)
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j < 2 else PP_ALIGN.CENTER
            for rr in p.runs:
                rr.font.size = Pt(12 if i == 0 else 13)
                rr.font.name = BODY
                rr.font.bold = i == 0
                rr.font.color.rgb = PAPER if i == 0 else INK
        cell.fill.solid()
        cell.fill.fore_color.rgb = INK if i == 0 else (TINT if i % 2 == 0 else PAPER)
HACK_SLIDE = s

# ============================================================================
# 11b. Follow-up runs: where the gain comes from, look-ahead reward, finer grid
# ============================================================================
FU = load_json(RE / "followup.json", None)
if FU:
    s = new_slide("Follow-ups: the policy adapts per class; two small fixes",
                  "Result 6 · Follow-up experiments")
    HR, LA, FI = FU["headroom"], FU["lookahead"], FU["fine"]
    p1 = lambda v: f"{100 * v:.1f}"
    cw3 = (W - 2 * M - Inches(0.5)) / 3
    xs3 = [M + i * (cw3 + Inches(0.25)) for i in range(3)]
    heads = ["1 · Per class or per image?", "2 · A look-ahead reward", "3 · A finer grid: 37 levels"]
    subs = ["Accuracy %; schedules picked on separate samples",
            "Accuracy % (collapsed seeds), mean of 3 seeds",
            "Learned Δt, terminal reward: accuracy % @ NFE"]
    for x, h, sb in zip(xs3, heads, subs):
        card(s, x, Inches(1.5), cw3, Inches(5.45))
        text(s, x + Inches(0.2), Inches(1.62), cw3 - Inches(0.4), Inches(0.4), h, size=16, color=INK, font=HEAD,
             bold=True)
        text(s, x + Inches(0.2), Inches(2.02), cw3 - Inches(0.4), Inches(0.3), sb, size=11, color=MUTED)
    tw = cw3 - Inches(0.4)
    cw = lambda f: Emu(int(tw * f))

    # 1. headroom: one schedule for all vs one per class vs the best per image
    rows = [["NFE", "one for all", "per class", "per image*"]]
    for n in ["2", "3", "4", "5"]:
        r = HR[n]
        rows.append([n, p1(r["global_acc_B"]), p1(r["class_oracle_acc_B"]), p1(r["image_oracle_acc_B"])])
    styled_table(s, rows, [cw(0.16), cw(0.28), cw(0.26), cw(0.30)], xs3[0] + Inches(0.2), Inches(2.4), size=13,
                 row_h=0.42, head_h=0.45, center_from=0)
    INF = load_json(RE / "informed.json", {})
    ok_runs = [r for k, r in INF.items() if k != "timing" and r["nfe"]["stoch"] > 3]
    wc = [r["stoch_vs_shuf_class"]["diff_pts"] for r in ok_runs]
    ac = [r["stoch_vs_shuf_all"]["diff_pts"] for r in ok_runs]
    text(s, xs3[0] + Inches(0.2), Inches(4.75), tw, Inches(2.15),
         [[("A schedule per class adds almost nothing ", {"bold": True, "color": INK}),
           ("from 3 calls on (≤ 0.7 points).", {})],
          [("The learned policy adapts per class: ", {"bold": True, "color": INK}),
           (f"giving its schedules to other images of the same class changes accuracy by {min(wc):+.1f} to "
            f"{max(wc):+.1f} points; to other classes, {-max(ac):+.1f} to {-min(ac):+.1f}.", {})],
          [("* Best schedule per image, after the fact: an optimistic ceiling.",
            {"size": 12, "color": MUTED})]], size=14, spacing=6)

    # 2. look-ahead reward: Q on a 4-jump ODE estimate instead of x̂0
    def la(e, k):
        st = LA[e][k]
        return p1(st["acc"]) + (f" ({st['n_stalled']})" if st["n_stalled"] else "")
    rows = [["η", "dense x̂₀", "look-ahead", "terminal"]]
    for e, lab in [("3e-2", "0.03"), ("1e-1", "0.1")]:
        rows.append([lab, la(e, "EA_D"), la(e, "EAL_D"), la(e, "EA_T")])
    styled_table(s, rows, [cw(0.16), cw(0.28), cw(0.28), cw(0.28)], xs3[1] + Inches(0.2), Inches(2.4), size=13,
                 row_h=0.42, head_h=0.45, center_from=1)
    sd = {k: LA["3e-2"][k]["adv_std_first30"] for k in ["EA_D", "EAL_D", "EA_T"]}
    ep = {k: LA["1e-1"][k]["epochs_to_95pct"] for k in ["EA_D", "EAL_D", "EA_T"]}
    text(s, xs3[1] + Inches(0.2), Inches(4.3), tw, Inches(2.6),
         [[("Scoring a 4-jump estimate ", {"bold": True, "color": INK}),
           ("instead of x̂₀ removes the collapse and has the lowest advantage spread "
            f"({sd['EAL_D']:.2f} vs {sd['EA_D']:.2f} and {sd['EA_T']:.2f} terminal), but at η = 0.1 it needs "
            f"{ep['EAL_D']:.0f} epochs to converge ({ep['EA_T']:.0f} terminal) and 3 extra calls per training step.",
            {})],
          [("Verdict: ", {"bold": True, "color": BLUE}),
           ("it fixes the dense reward's failure and ties the terminal reward; it does not beat it.", {})]],
         size=14, spacing=6)

    # 3. 37-level grid: learned Δt (terminal) vs the 10-level grid
    rows = [["η", "10 levels", "37 levels"]]
    for e, lab in [("1e-2", "0.01"), ("3e-2", "0.03"), ("1e-1", "0.1")]:
        a, b = FI["coarse_10level"][e], FI["runs"][e]
        rows.append([lab, f"{p1(a['acc'])} @ {a['nfe']:.1f}", f"{p1(b['acc'])} @ {b['nfe']:.1f}"])
    styled_table(s, rows, [cw(0.2), cw(0.4), cw(0.4)], xs3[2] + Inches(0.2), Inches(2.4), size=13, row_h=0.42,
                 head_h=0.45, center_from=1)
    fr = [r for st in FI["runs"].values() for r in st["runs"]]
    bad = [r for r in fr if r["gain_acc_fine"] <= -2]
    f1 = FI["runs"]["1e-2"]
    k2, c2 = FI["baselines"]["karras"]["2"], FI["baselines"]["coarse"]["2"]
    text(s, xs3[2] + Inches(0.2), Inches(4.3), tw, Inches(2.6),
         [[("Fixed schedules gain only at 2 calls: ", {"bold": True, "color": INK}),
           (f"{'·'.join(map(str, k2['schedule']))} reaches {p1(k2['acc_eval'])}% vs {p1(c2['acc_eval'])}%. From 3 "
            f"calls on, none of {FI['search_n']} random or Karras-style fine schedules beats the best 10-level one.",
            {})],
          [("The learned policy uses it ", {"bold": True, "color": INK}),
           (f"to buy quality with calls: {p1(f1['acc'])}% and FID {f1['fid']:.1f} at {f1['nfe']:.0f} calls, "
            f"{min(r['gain_acc_fine'] for r in f1['runs']):+.1f} to {max(r['gain_acc_fine'] for r in f1['runs']):+.1f} "
            f"points and {-max(r['gain_fid_fine'] for r in f1['runs']):.1f}–{-min(r['gain_fid_fine'] for r in f1['runs']):.1f} "
            "FID better than the best fixed mix"
            + "".join(f". One η = {float(r['run'].split('_eta')[1].split('_s')[0]):g} run is {-r['gain_acc_fine']:.1f} "
                      "points below it" for r in bad) + ".", {})]],
         size=14, spacing=6)

# ============================================================================
# 11c. Robustness: paired tests on the same noise, shuffled schedules, swapped classifiers
# ============================================================================
if FU and FU.get("informed") and FU.get("swap", {}).get("1e-1"):
    s = new_slide("Robustness: the same noise, and another reward",
                  "Result 7 · Robustness checks")
    IN, SW = FU["informed"], FU["swap"]
    p1 = lambda v: f"{100 * v:.1f}"
    seeds = lambda d, p: "  ".join(f"{x:+.1f}" + ("*" if q < 0.01 else "") for x, q in zip(d, p))
    rows = [["Learned Δt (seeds pooled)", "NFE", "learned", "shuffled\nin class", "shuffled\nacross classes",
             "learned − best fixed\n(per seed)"]]
    for k, lab in [("EA_T_eta3e-2", "terminal, η = 0.03"), ("EA_T_eta1e-1", "terminal, η = 0.1"),
                   ("EA_D_eta3e-2", "dense, η = 0.03"), ("EA_D_eta1e-1", "dense, η = 0.1 †"),
                   ("EF_T_eta3e-2", "37 levels, terminal, η = 0.03"), ("EF_T_eta1e-2", "37 levels, terminal, η = 0.01")]:
        r = IN[k]
        rows.append([lab, f"{r['nfe']:.1f}", p1(r["acc"]["stoch"]), p1(r["acc"]["shuf_class"]),
                     p1(r["acc"]["shuf_all"]), seeds(r["stoch_vs_fixed"]["diff_pts"], r["stoch_vs_fixed"]["p_sign"])])
    TW = Inches(8.15)
    styled_table(s, rows, [Emu(int(TW * f)) for f in [0.33, 0.08, 0.11, 0.13, 0.15, 0.20]], M, Inches(1.5),
                 size=12, row_h=0.4, head_h=0.62, center_from=1)
    gd = [x for k, r in IN.items() if k != "timing" for x in r["greedy_vs_stoch"]["diff_pts"]]
    text(s, M, Inches(4.66), TW, Inches(0.5),
         "Held-out accuracy %, 500 images per class per seed, the same starting noise in every column. "
         "* p < 0.01 (exact sign test on images one gets right and the other wrong). † collapsed seed left out.",
         size=11, color=MUTED)
    tm = IN["timing"]
    bullets(s, M, Inches(5.2), TW, Inches(1.75), [
        [("Within a class, the image–schedule match carries no information; ", {"bold": True, "color": INK}),
         ("across classes it does. The greedy policy scores within "
          f"{max(abs(x) for x in gd):.1f} points of the stochastic one.", {})],
        [("On the same noise, 10-level policies tie the best fixed schedule. ", {"bold": True, "color": INK}),
         ("The 37-level policy at η = 0.01 is the one clear win: +1.3 and +1.5 points over the best fixed "
          "8-call schedule.", {})],
        [("Cost: ", {"bold": True, "color": INK}),
         (f"the controller adds {tm['overhead_pct']:.1f}% to a network call ({tm['ms_per_image_call']:.2f} ms per "
          "image, RTX 2080 Ti).", {})]], size=13, gap=4)

    XR2 = M + TW + Inches(0.3)
    WR2 = W - M - XR2
    card(s, XR2, Inches(1.5), WR2, Inches(5.45), fill=TINT_WARM)
    text(s, XR2 + Inches(0.2), Inches(1.62), WR2 - Inches(0.4), Inches(0.7),
         "Swap the classifiers: ViT as reward, ResNet-18 as judge", size=16, color=INK, font=HEAD, bold=True)
    rows = [["η", "NFE", "judge acc.", "vs fixed mix"]]
    for e, lab in [("3e-2", "0.03"), ("1e-1", "0.1")]:
        r = SW[e]
        rows.append([lab, f"{r['nfe']:.1f}", p1(r["acc"]), f"{min(r['gain_acc']):+.1f} to {max(r['gain_acc']):+.1f}"])
    tw2 = WR2 - Inches(0.4)
    styled_table(s, rows, [Emu(int(tw2 * f)) for f in [0.16, 0.18, 0.28, 0.38]], XR2 + Inches(0.2), Inches(2.45),
                 size=12, row_h=0.4, head_h=0.45, center_from=1)
    text(s, XR2 + Inches(0.2), Inches(3.85), tw2, Inches(3.0),
         [[("The ViT is confident early, ", {"bold": True, "color": INK}),
           ("so calls look expensive: the controller stops at about 3 calls instead of 4–5.", {})],
          [("Judged by the ResNet, ", {"bold": True, "color": INK}),
           ("it is at or below the best fixed mix (3 seeds each).", {})],
          [("So: ", {"bold": True, "color": BLUE}),
           ("the learned schedule is fitted to its reward. The tie with fixed schedules holds for our reward–judge "
            "pair, not for any pair.", {})]], size=13, spacing=6)

# ============================================================================
# 12. Takeaways
# ============================================================================
TAKE = new_slide("What we can and cannot claim at the midterm", "Takeaways")

# ============================================================================
# 13. Plan
# ============================================================================
s = new_slide("Plan to the final", "Next steps")
plan = [("Week 1", "CTM checkpoint",
         "Official CIFAR-10 CTM (Kim et al.); wrap G(x_t, t, s) and x̂₀ = G(x_t, t, 0) in the same interface as EDM."),
        ("Week 2", "RQ1 + RQ2 on CTM",
         "Reliability of CTM's x̂₀ (expected to match the ODE-endpoint curve), then dense vs terminal again."),
        ("Weeks 3–4", "Controller on CTM",
         "η sweep vs all fixed schedules at matched NFE and wall-clock (incl. reward cost); ImageNet-64 inference."),
        ("Weeks 5–6", "RL fine-tuning",
         "LoRA on the generator with γ-stochastic jumps (DDPO-style), terminal vs dense, with a proximity term."),
        ("Week 7", "Evaluation + report",
         "FID / precision / recall, held-out judge, per-class results, runtime; quality vs NFE and vs time.")]
for i, (wk, h, d) in enumerate(plan):
    y = Inches(1.6) + i * Inches(1.0)
    card(s, M, y, W - 2 * M, Inches(0.86), fill=TINT if i % 2 == 0 else PAPER)
    text(s, M + Inches(0.25), y + Inches(0.12), Inches(1.6), Inches(0.6), wk, size=15, color=BLUE, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, M + Inches(1.9), y + Inches(0.12), Inches(2.6), Inches(0.6), h, size=17, color=INK, font=HEAD,
         bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, M + Inches(4.5), y + Inches(0.1), Inches(7.5), Inches(0.7), d, size=14, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================================
# 14. Close
# ============================================================================
s = new_slide(dark=True)
text(s, M, Inches(2.3), Inches(12), Inches(1.0), "Questions", size=48, color=PAPER, font=HEAD, bold=True)
text(s, M, Inches(3.5), Inches(11.5), Inches(2.5),
     ["Code, logs and figures: experiments/, results_edm/ and results/ in our project repository",
      "Pretrained EDM networks: NVlabs/edm (Karras et al., 2022), CC BY-NC-SA 4.0",
      "Docs: docs/01_project_understanding.md · 02_roadmap_tractable_path.md · 03_code_assessment.md · 04_edm_stage.md",
      "Backup slides after this one: related work, key equations, more samples"],
     size=17, color=RGBColor(0xCF, 0xD6, 0xE4), spacing=10)

# ============================================================================
# Appendix A1. Related work: diffusion and few-step generation
# ============================================================================
s = new_slide("Related work I: from diffusion to few-step generators", "Appendix · Related work")
REL1 = [["Work", "Idea", "Relation to this project"],
        ["DDPM (Ho et al., NeurIPS 2020)", "Learn to reverse a fixed noising process; about 1,000 sampling steps.",
         "The model family we start from."],
        ["Score SDE (Song et al., ICLR 2021)", "Diffusion as an SDE; its probability-flow ODE is a deterministic "
                                               "sampler.", "Our sampler follows the PF-ODE."],
        ["DDIM (Song, Meng & Ermon, ICLR 2021)", "Deterministic jumps that skip steps.",
         "Our jump between noise levels."],
        ["EDM (Karras et al., NeurIPS 2022)", "σ-parameterisation, ρ = 7 noise levels, Heun sampler (35 NFE on "
                                              "CIFAR-10).", "Our generator, noise levels and baselines."],
        ["DPM-Solver (Lu et al., NeurIPS 2022)", "High-order ODE solvers; good samples in 10–20 NFE.",
         "Few steps through a better solver, still a fixed schedule."],
        ["Progressive distillation (Salimans & Ho, ICLR 2022)", "Distil a sampler into one with half the steps, "
                                                                "repeatedly.", "Few steps by retraining the network."],
        ["Consistency models (Song et al., ICML 2023)", "Map any point of an ODE path to its end in one call; "
                                                        "multi-step by re-noising.", "The s = 0 case of CTM."],
        ["CTM (Kim et al., ICLR 2024)", "G(x_t, t, s): jump between any two times; γ-sampling.",
         "Target generator for the final; the controller's action space."]]
styled_table(s, REL1, [Inches(3.6), Inches(4.75), Inches(3.78)], M, Inches(1.55), size=12, row_h=0.6)

# ============================================================================
# Appendix A2. Related work: RL, rewards and schedules
# ============================================================================
s = new_slide("Related work II: schedules, RL and rewards for diffusion", "Appendix · Related work")
REL2 = [["Work", "Idea", "Relation to this project"],
        ["Watson et al. (2021)", "Choose sampling timesteps by dynamic programming.",
         "Schedule search: one schedule for all images."],
        ["Align Your Steps (Sabour, Fidler & Kreis, ICML 2024)", "Optimise the sampling schedule for a given model "
                                                                 "and solver.",
         "Our best-fixed-schedule baseline plays this role (exhaustive search)."],
        ["DDPO (Black et al., ICLR 2024)", "Denoising as an MDP; policy-gradient fine-tuning of the generator on a "
                                           "final-image reward.",
         "Same MDP view; we train a sampler policy and add dense rewards."],
        ["DPOK (Fan et al., NeurIPS 2023)", "Online RL fine-tuning with a KL term to the pretrained model.",
         "The proximity term we plan for generator fine-tuning."],
        ["ReFL / DRaFT (Xu et al., NeurIPS 2023; Clark et al., ICLR 2024)",
         "Back-propagate a differentiable reward through sampling.", "Gradient alternative; needs a differentiable Q."],
        ["Diffusion-DPO (Wallace et al., CVPR 2024)", "Preference optimisation from offline pairs.",
         "Offline alternative to online RL."],
        ["Process supervision (Lightman et al., ICLR 2024)", "Reward each reasoning step, not only the answer.",
         "The process-reward idea, moved to sampling steps."],
        ["Potential-based shaping (Ng, Harada & Russell, ICML 1999)", "Adding Φ(s′) − Φ(s) keeps the optimal policy.",
         "Why our dense reward is safe (Φ = Q(x̂₀))."],
        ["Reward over-optimisation (Gao, Schulman & Hilton, ICML 2023)",
         "Optimising a proxy reward eventually hurts the true objective.", "RQ4: seen on unconditional EDM."],
        ["PPO, GAE (Schulman et al., 2017; ICLR 2016)", "Clipped policy updates; λ-weighted advantages.",
         "Our optimiser."]]
styled_table(s, REL2, [Inches(3.9), Inches(4.55), Inches(3.68)], M, Inches(1.5), size=11, row_h=0.48,
             head_h=0.4)

# ============================================================================
# Appendix A3. Key equations: training and evaluation
# ============================================================================
s = new_slide("Key equations: how we train and how we measure", "Appendix · Equations")
y = eq_block(s, M, Inches(1.5), Inches(6.3), "PPO objective (clipped policy gradient)",
             r"L(\theta) = \mathbb{E}_k\left[\min\left(\rho_k A_k,\ \mathrm{clip}(\rho_k, 1-\epsilon, 1+\epsilon)\,"
             r"A_k\right)\right]",
             "raise the probability of actions that went better than expected (A > 0), but never by more than "
             "ε = 0.2 per update. ρ_k is the new/old probability of the action.", size=19, wh=0.85)
eq_block(s, M, y, Inches(6.3), "Advantage (GAE)",
         r"A_k = \sum_{l \geq 0} (\gamma\lambda)^l\,\delta_{k+l},\qquad \delta_k = r_k + \gamma\,V(s_{k+1}) - V(s_k)",
         "how much better this step went than the value net predicted, smoothed over later steps "
         "(γ = 1, λ = 0.95).", size=19, wh=0.6)
X3 = Inches(7.3)
y = eq_block(s, X3, Inches(1.5), W - M - X3, "Noise levels (Karras et al., ρ = 7)",
             r"\sigma_i = \left(\sigma_{\max}^{1/\rho} + \frac{i}{9}\left(\sigma_{\min}^{1/\rho} - "
             r"\sigma_{\max}^{1/\rho}\right)\right)^{\rho}",
             "10 levels from σ = 80 to 0.002, dense near the data, sparse near pure noise; plus σ = 0.", size=19,
             wh=0.6)
eq_block(s, X3, y, W - M - X3, "Fréchet Inception Distance",
         r"\mathrm{FID} = \Vert \mu_r - \mu_g\Vert^2 + \mathrm{Tr}\left(\Sigma_r + \Sigma_g - "
         r"2\,(\Sigma_r\Sigma_g)^{1/2}\right)",
         "distance between Inception-feature statistics of real and generated images; lower is better. We use "
         "5,000 samples against the 5 target classes.", size=19, wh=0.85)


# ============================================================================
# 10. Samples
# ============================================================================
s = new_slide("What the controller buys at 4–5 network calls", "Backup · Samples")
if (RE / "fig_samples_edm.png").exists():
    picture(s, RE / "fig_samples_edm.png", M, Inches(1.55), w=W - 2 * M, name="Samples EDM")
bullets(s, M, Inches(5.0), W - 2 * M, Inches(1.8), [
    [("Same model, same noise, different schedules. ", {"bold": True, "color": INK}),
     ("The fixed 3-step schedule leaves most images blurry; the learned controllers spend 1–2 more calls and get "
      "sharp images of the right class.", {})],
    [("Right panel: ", {"bold": True, "color": INK}),
     ("on the unconditional model the step size cannot pick the class, and RL settles on grey blobs (RQ4).", {})]],
    size=15)
SAMPLES_SLIDE = s

# ============================================================================
# Findings that depend on the numbers: captions, takeaways, speaker notes
# ============================================================================
def f0(x, d=0):
    return "?" if x != x else f"{x:.{d}f}"


ea = {(r, e): E.get(f"EA_{r}_eta{e}") for r in "TD" for e, _ in ETAS_E}
# per run: learned minus the best mixture of fixed schedules with the same average NFE
EA_SEEDS = [(f"EA_{r}_eta{e}", lab, row) for r in "TD" for e, lab in ETAS_E for row in seed_rows(f"EA_{r}_eta{e}")]
gains = [100 * (row["acc_eval"] - interp_best(row["nfe"])) for _, _, row in EA_SEEDS]
fid_gains = [row["fid_sel5"] - interp_best(row["nfe"], "fid_sel5") for _, _, row in EA_SEEDS if "fid_sel5" in row]


def rq3_phrase():
    na, nf = sum(g >= 0 for g in gains), sum(g <= 0 for g in fid_gains)
    return (f"higher held-out accuracy in {na} of {len(gains)} runs (median {np.median(gains):+.1f} points) and "
            f"lower FID in {nf} of {len(fid_gains)} (median {np.median(fid_gains):+.1f})")


hi_eta = [ea[(r, "1e-1")] for r in "TD" if ea[(r, "1e-1")]]
hi_acc = (min(pct(v) for v in hi_eta), max(pct(v) for v in hi_eta)) if hi_eta else None
hi_nfe = (min(m_(v, "nfe") for v in hi_eta), max(m_(v, "nfe") for v in hi_eta)) if hi_eta else None
VAR_DROP = {}
for b in ["EA_{}_eta3e-2", "EAG_{}_eta3e-2", "EG_{}"]:
    t_, d_ = VAR_E.get(b.format("T")), VAR_E.get(b.format("D"))
    if t_ and d_:
        VAR_DROP[b] = 100 * (1 - d_["adv_std_first30"] / t_["adv_std_first30"])
dt_gap = [pct(ea[("D", e)]) - pct(ea[("T", e)]) for e in ["3e-2", "1e-2"] if ea.get(("D", e)) and ea.get(("T", e))]

# learned-Δt seeds that stalled in a short, low-quality schedule
STALLED = [(n, lab, row) for n, lab, row in EA_SEEDS  # far fewer steps than the median seed of the same setting
           if row["nfe"] < 0.75 * np.median([r["nfe"] for m, _, r in EA_SEEDS if m == n])]
GAMMA = {}  # mean γ the policy uses at the end of training (sigmoid output, starts at ~0.5)
for k in ["EG_T", "EG_D", "EAG_T_eta3e-2", "EAG_D_eta3e-2"]:
    cs = curves_e(k, "omega_mean")
    if cs:
        GAMMA[k] = (float(np.mean([c["omega_mean"].iloc[:5].mean() for c in cs])),
                    float(np.mean([c["omega_mean"].iloc[-5:].mean() for c in cs])))


def stall_text():
    if not STALLED:
        return f"none of the {len(EA_SEEDS)} learned-Δt runs stalled."
    parts = [f"{'dense' if '_D_' in n else 'terminal'}, η = {lab}: {row['nfe']:.1f} NFE, {100 * row['acc_eval']:.0f}%"
             for n, lab, row in STALLED]
    return (f"{len(STALLED)} of {len(EA_SEEDS)} learned-Δt runs settled on far fewer steps than their other seeds "
            f"({'; '.join(parts)}): " + ("still above" if all(row["acc_eval"] >= interp_best(row["nfe"])
                                                             for _, _, row in STALLED) else "below") +
            " the best mix of fixed schedules in accuracy.")


s = RQ3_SLIDE
if gains:
    card(s, M, Inches(5.85), W - 2 * M, Inches(1.05), fill=TINT)
    text(s, M + Inches(0.3), Inches(5.9), W - 2 * M - Inches(0.6), Inches(0.95),
         [[("Against the best mix of fixed schedules at the same average NFE: ", {"bold": True, "color": INK}),
           (rq3_phrase() + ". The fixed schedules were picked with the held-out judge itself; the controller "
            "only sees the ResNet reward.", {})],
          [("η picks the operating point. ", {"bold": True, "color": BLUE}), (stall_text(), {})]],
         size=13, spacing=4, anchor=MSO_ANCHOR.MIDDLE)

s = TABLE_SLIDE
if GAMMA:
    g_eg = GAMMA.get("EG_T", (float("nan"),) * 2)
    text(s, M, Inches(5.45), W - 2 * M, Inches(1.5),
         [[("Step size is the useful action. ", {"bold": True, "color": INK}),
           (f"Learning Δt lifts held-out accuracy from {pct(E.get('ET')):.0f}% to {pct(E.get('EA_T_eta3e-2')):.0f}% "
            f"and cuts FID from {m_(E.get('ET'), 'fid_sel5'):.0f} to {m_(E.get('EA_T_eta3e-2'), 'fid_sel5'):.0f} "
            "for about 2 more network calls.", {})],
          [("CTM's stochasticity γ does nothing here: ", {"bold": True, "color": INK}),
           (f"the policy leaves it near its initial value ({g_eg[0]:.2f} → {g_eg[1]:.2f} with fixed Δt), and "
            "results match γ = 0 within seed noise. ", {}),
           ("Terminal and dense rewards end at the same point.", {"bold": True, "color": BLUE})]],
         size=14, spacing=8)

hi_runs = [(n, row) for n, lab, row in EA_SEEDS if lab in ("0.1", "0.15")]
n_hi_d, n_hi_t = sum("_D_" in n for n, _ in hi_runs), sum("_T_" in n for n, _ in hi_runs)
n_stall_d = sum("_D_" in n for n, _, _ in STALLED)
n_stall_t = sum("_T_" in n for n, _, _ in STALLED)
s = CURVE_SLIDE
if VAR_E:
    conv = {k: VAR_E[k]["epochs_to_95pct"] for k in VAR_E}
    ct, cd_ = conv.get("EA_T_eta3e-2"), conv.get("EA_D_eta3e-2")
    card(s, M, Inches(5.75), W - 2 * M, Inches(1.05), fill=TINT)
    text(s, M + Inches(0.3), Inches(5.83), W - 2 * M - Inches(0.6), Inches(0.9),
         [[("Same optimum, as the shaping argument predicts. ", {"bold": True, "color": INK}),
           ((f"Dense reward changes the raw advantage std (first 30 epochs) by {-max(VAR_DROP.values()):+.0f} to "
             f"{-min(VAR_DROP.values()):+.0f}%" if VAR_DROP else "") +
            (f"; epochs to 95% of the final reward: {ct:.0f} terminal vs {cd_:.0f} dense (Δt, η = 0.03)"
             if ct is not None and cd_ is not None else "") +
            (f"; at η ≤ 0.03 final accuracy differs by {min(dt_gap):+.1f} to {max(dt_gap):+.1f} points." if dt_gap
             else "."), {})],
          [("But at η ≥ 0.1, ", {"bold": True, "color": BLUE}),
           (f"{n_stall_d} of {n_hi_d} dense runs and {n_stall_t} of {n_hi_t} terminal runs stopped far too early. "
            "Consistent with RQ1: early ΔQ(x̂₀) terms are noise, so the step cost dominates them.", {})]],
         size=13, spacing=4, anchor=MSO_ANCHOR.MIDDLE)

s = HACK_SLIDE
ut, uag = E.get("UT"), E.get("UAG_D_eta1e-2")
text(s, M, Inches(5.45), W - 2 * M, Inches(1.5),
     [[("Unconditional generators: ", {"bold": True, "color": INK}),
       ("the actions barely move the class, so the reward cannot be raised honestly. On the small testbed RL found "
        "noise images the ResNet likes; on EDM it " +
        (f"drops to {m_(uag, 'nfe'):.1f} steps: reward {m_(ut, 'p_reward'):.2f} → {m_(uag, 'p_reward'):.2f}, "
         f"held-out {pct(ut):.0f}% → {pct(uag):.0f}%, FID {m_(ut, 'fid_all10'):.0f} → {m_(uag, 'fid_all10'):.0f}."
         if ut and uag else "collapses to the cheapest path."), {})],
      [("Conditional EDM: ", {"bold": True, "color": INK}),
       ("reward gains match held-out accuracy and FID gains. ", {}),
       ("Lesson: ", {"bold": True, "color": BLUE}),
       ("report every reward gain next to a held-out judge and FID.", {})]], size=13, spacing=8)

LEARNED = load_json(RE / "learned_schedules.json", {})


def effective(seq):
    """Schedule as actually executed: the last jump is clamped at the clean level."""
    out, left = [], 10
    for d in seq:
        out.append(min(d, left))
        left -= out[-1]
    return out


def learned_text(run="EA_T_eta1e-1_s0", lab="0.1"):
    r = LEARNED.get(run)
    if not r:
        return ""
    top, frac = r["top5"][0]
    eff = effective(top)
    n = len(eff)
    bf = best_fixed(n)
    same = bf and list(bf["schedule"]) == eff
    return (f" What does it learn? At eta {lab} the most common schedule, used for {100 * frac:.0f} percent of images, "
            f"is effectively {sched({'schedule': eff})}" +
            (", which is exactly the best fixed schedule with that many steps" if same else "") +
            f"; in total it uses {r['distinct']} different schedules. Within a class the choice is mostly the policy's "
            "sampling noise; between classes it is real (see the robustness slide).")


def per_class_text(run="EA_T_eta1.5e-1_s0", lab="0.15"):
    """How the policy splits its steps across classes at a high step cost."""
    r = LEARNED.get(run)
    if not r:
        return ""
    groups = {}
    for c, (seq, frac) in r["per_class_top"].items():
        groups.setdefault(tuple(effective(seq)), []).append((c, frac))
    if len(groups) < 2:
        return ""
    parts = [f"{', '.join(c for c, _ in cs)} → {sched({'schedule': list(k)})} "
             f"({'all' if min(f for _, f in cs) > 0.995 else f'{100 * min(f for _, f in cs):.0f}%'} of their images)" for k, cs in sorted(groups.items(), key=lambda t: -len(t[0]))]
    return f"At η = {lab} it allocates steps by class: " + "; ".join(parts) + "."


# ---- takeaways ----
s = TAKE
c_lo = REL["cond"][0]["ode_agreement"] if REL.get("cond") else float("nan")
d_lo = REL["cond"][0]["agreement"] if REL.get("cond") else float("nan")
b3 = max([r for r in SCREEN if r["nfe"] == 3], key=lambda r: r["acc_eval"]) if SCREEN else None
w3 = min([r for r in SCREEN if r["nfe"] == 3], key=lambda r: r["acc_eval"]) if SCREEN else None
colw2 = Inches(5.95)
for ci, (head, fill, items) in enumerate([
    ("Supported by our data", RGBColor(0xE4, 0xEE, 0xFB), [
        (f"The schedule matters: at 3 network calls, held-out accuracy ranges {100 * w3['acc_eval']:.0f}–"
         f"{100 * b3['acc_eval']:.0f}% across fixed schedules." if b3 else "Fixed schedules: pending."),
        (f"RQ3: a PPO step-size controller matches the best fixed schedule at equal NFE: {rq3_phrase()}."
         if gains
         else "RQ3: pending."),
        (f"RQ1: the denoiser's x̂₀ predicts the final class {100 * d_lo:.0f}% of the time at σ = 80; the ODE end "
         f"point (what a CTM returns) {100 * c_lo:.0f}%." if REL else "RQ1: pending."),
        (f"RQ2: dense and terminal rewards reach the same quality at η ≤ 0.03, as shaping predicts; at η ≥ 0.1 "
         f"dense runs collapsed more often ({n_stall_d}/{n_hi_d} vs {n_stall_t}/{n_hi_t})"
         + (f"; a 4-jump look-ahead reward removes that ({sum(FU['lookahead'][e]['EAL_D']['n_stalled'] for e in FU['lookahead'])}"
            f"/{sum(FU['lookahead'][e]['EAL_D']['n'] for e in FU['lookahead'])})." if FU else ".")),
        ("At a high step cost the controller allocates steps per class, e.g. 4 steps for automobiles and 1 for "
         "the harder classes: a fairness risk to report." if per_class_text() else ""),
        "RQ4: if the actions cannot raise the true score, RL exploits the reward or the step cost.",
        ("37-level grid, η = 0.01: beats the best fixed schedule on the same noise by "
         + ", ".join(f"{x:+.1f}" for x in FU["informed"]["EF_T_eta1e-2"]["stoch_vs_fixed"]["diff_pts"])
         + " points, p < 0.01." if FU and FU.get("informed") else "")]),
    ("Not supported (yet)", TINT_WARM, [
        "Anything measured on a trained CTM: EDM is CTM's teacher, not a CTM.",
        "Dense rewards beating terminal: with x̂₀ they add noise early; a 4-jump look-ahead only ties terminal.",
        "Large gains over a well-chosen fixed schedule: at ≥ 4 NFE both are near the 95% ceiling.",
        "Wall-clock gains: we count NFE; the dense reward also costs a classifier call per step.",
        "Per-image adaptation: within a class the learned schedules are interchangeable.",
        "Robustness to the reward: with the ViT as reward, the ResNet judge puts it at or below fixed.",
        "Stochasticity γ as a useful action."])]):
    x = M + ci * (colw2 + Inches(0.23))
    card(s, x, Inches(1.5), colw2, Inches(4.95), fill=fill)
    text(s, x + Inches(0.3), Inches(1.65), colw2 - Inches(0.6), Inches(0.4), head, size=19, color=INK, font=HEAD,
         bold=True)
    bullets(s, x + Inches(0.3), Inches(2.1), colw2 - Inches(0.6), Inches(4.3), [i for i in items if i], size=13, gap=4)
text(s, M, Inches(6.5), W - 2 * M, Inches(0.5),
     [[("Design consequence for the final: ", {"bold": True, "color": BLUE}),
       ("the dense reward needs an x̂₀ that is informative early. Our 4-jump look-ahead buys that with 3 extra calls; "
        "a CTM gives it in one, and the controller and evaluation are ready for it.", {})]], size=14)

# ---- speaker notes (also exported as the presenter script) ----
et, ea3t, ea3d = E.get("ET"), E.get("EA_T_eta3e-2"), E.get("EA_D_eta3e-2")
b10 = best_fixed(10)
NOTES = [
    ("Title", 0.5,
     "Hello, we are Team 1. Our project is RL-CTM: can dense, step-by-step rewards help a few-step generative "
     "sampler decide where to step? In this midterm talk we show the formulation, a step-size controller trained "
     "with PPO on a strong pretrained diffusion model, what it gains over fixed schedules, and what we learned "
     "about dense rewards."),
    ("Setup", 1.2,
     "Our generator is the pretrained EDM network for CIFAR-10 from NVIDIA, the same network CTM is distilled "
     "from. We use ten Karras noise levels from sigma 80 to 0.002, and the deterministic jump between levels "
     "shown here. The task is a target class out of five, given to the conditional model as its label. The "
     "reward is a ResNet-18's probability of the target class. The policy sees pooled U-Net features and picks "
     "the step size, and optionally gamma. We evaluate with a ViT that the controller never sees, and with FID, "
     "precision and recall against the five classes. Every configuration has three seeds. The picture shows one "
     "three-step path: the state and its clean estimate at each step."),
    ("RQ1: reliability", 1.4,
     "First question: can the intermediate clean estimate serve as a reward? We ran a thousand ten-step paths "
     "without RL and, at every state, asked whether the class of the clean estimate matches the class of the "
     f"final image. EDM's own estimate, the orange line, is a blurry average early on: {100 * d_lo:.0f} percent "
     "agreement at sigma 80, and it becomes reliable only "
     "around sigma 1.5. That is the estimate our dense reward uses. The blue line instead solves the ODE from "
     f"the same state to the end, which is what an ideal CTM returns in one call: {100 * c_lo:.0f} percent "
     "already at sigma 80. So a dense reward is only informative early if it uses a CTM-style estimate. That is "
     "the main motivation for moving to a real CTM."),
    ("All fixed schedules", 1.0,
     f"How much do these decisions matter? Before any RL, we measured every fixed schedule: all {len(SCREEN)} ways to reach the end with steps of 1, 2, 4, "
     "8 or 10 levels, where the final jump to the clean level may be shorter because it stops at zero. "
     f"At three network calls the held-out accuracy goes from {100 * w3['acc_eval']:.0f} to "
     f"{100 * b3['acc_eval']:.0f} percent depending only on where the steps go. Ten steps reach "
     f"{100 * b10['acc_eval']:.0f} percent. So there is a lot to gain at two to five calls, and the black line is "
     "the strongest possible fixed baseline: we picked it using the held-out judge itself."),
    ("RQ3: learned vs fixed", 1.5,
     "Now the controller. Each orange or blue dot is one trained policy, for three seeds and several step costs "
     "eta; grey is the best fixed schedule at each number of calls, re-measured on fresh samples. Run by run, "
     "we compare each policy with the best random mix of two fixed schedules that uses the same average "
     f"number of calls, because a controller can also mix. The controller has {rq3_phrase()}. So it ties with "
     "the best fixed schedule rather than beating it. That baseline is strong: it is the best of "
     f"{len(SCREEN)} schedules, picked with the held-out judge, and at four or more calls everything is close to the "
     "95 percent ceiling. What the controller adds is that it finds this schedule from the reward alone, adapts it "
     "per class, and moves along the curve smoothly as eta changes. "
     + (stall_text() + learned_text() + " " + per_class_text()).replace("η", "eta")),
    ("Ablation", 1.2,
     "The ablation, with eta 0.03. The fixed three-step schedule gets "
     f"{pct(et):.0f} percent. Learning the step size gets {pct(ea3t):.0f} percent with terminal reward and "
     f"{pct(ea3d):.0f} with dense reward, and FID drops from {m_(et, 'fid_sel5'):.0f} to about "
     f"{m_(ea3t, 'fid_sel5'):.0f}. Learning gamma alone does nothing: the policy keeps it near its starting value "
     "and the results equal the fixed schedule. Adding gamma to the step size does not help either. Terminal and "
     "dense rewards end at the same place."),
    ("RQ2: dense vs terminal", 1.0,
     "The learning curves, averaged over three seeds. Dense reward has a somewhat smaller advantage spread "
     f"and reaches 95 percent of its final reward a little earlier, about {VAR_E['EA_D_eta3e-2']['epochs_to_95pct']:.0f} "
     f"versus {VAR_E['EA_T_eta3e-2']['epochs_to_95pct']:.0f} epochs for the step-size controller, but both "
     "converge to the same reward at eta 0.03, as the shaping argument predicts. RQ1 explains why the gain is "
     "small: early in sampling, the denoiser's estimate has almost no class information, so the early dense terms "
     "are mostly noise. The right panel shows the downside at eta 0.1: "
     f"over both high step costs, {n_stall_d} of {n_hi_d} dense runs stopped far too early, against {n_stall_t} "
     f"of {n_hi_t} terminal runs. Noisy early rewards next to a large step cost make stopping look attractive."),
    ("Samples", 0.8,
     "Samples, six per class. On the left, the fixed three-step schedule: many images are blurry or the wrong "
     "class. The two learned controllers at four and five calls produce sharper images of the right class. On "
     "the right, the unconditional model: the controller cannot choose the class with the step size alone, "
     "stops after one or two steps and produces grey blobs, which the reward classifier still likes."),
] + ([
    ("Examples: fixed vs learned", 1.1,
     "To see what the numbers mean, we pushed the same starting noise through two samplers. Top row: the best "
     "four-call fixed schedule. Bottom row: the learned controller at eta 0.1. The label is what the held-out ViT "
     f"says. Out of {EX['n']} images, RL fixes {EX['learned_fixes']} and breaks {EX['learned_breaks']}, so "
     f"accuracy goes from {100 * EX['acc_fixed']:.0f} to {100 * EX['acc_learned']:.0f} percent for a quarter of "
     f"a call more. Be careful with this number: on 2,500 other images the same run is only 0.4 points ahead, "
     "which is not significant, so this sample is on the lucky side. "
     f"Most fixes, {ex_fix_short} of {EX['learned_fixes']}, are paths whose last jump is shorter, "
     "two or three levels instead of four; the fixed schedule's final big jump leaves blur that the "
     f"judge misreads. On the right, {EX['both_wrong']} images fail under both, and the two versions look "
     "almost the same: the object is decided after the first jump, so the later step sizes cannot change it."),
    ("Examples: a learned rollout", 1.0,
     "This is what the controller sees. Each column is the clean estimate before a network call. At sigma 80 it "
     "is a grey blur and the reward probability is near zero, so a dense reward has nothing to say at the first "
     "step. That is RQ1 in one picture. After the first big jump the object is visible, and the controller "
     "switches to small steps. The second car is already clear at sigma 1.5, and that path finishes in one jump "
     "with three calls instead of five. The last row fails: the layout already looks like a ship at sigma 4, and "
     "no later step changes that."),
    ("Examples: failure modes", 1.1,
     "Three ways it fails. Left: two seeds of the same dense-reward setting on the same noise. The collapsed "
     "seed learned to jump straight to the end for every frog, one call and zero frog accuracy, and uses three "
     "calls for the other classes. That is a local optimum of the step cost. Middle: on the conditional model the "
     f"reward and the judge almost always agree; only {EX['reward_confident_judge_wrong']} of {EX['n']} samples "
     "have a confident reward and a wrong judge, and some of those look like judge mistakes. Right: on the "
     "unconditional model the controller returns grey blobs, and the ResNet still gives them up to "
     f"{uh['p_reward_max']:.2f} for the target class. That is the reward hacking we quantify on the next slide."),
] if EX else []) + [
    ("RQ4: reward hacking", 1.2,
     "When does the controller game the reward? On our small unconditional testbed, RL found noise images that "
     "the ResNet scores highly; the held-out judge and FID caught it. On the unconditional EDM, the step size "
     "cannot steer the class, and the controller learns to stop after one or two steps. The grey blobs it makes "
     f"score higher under the ResNet than real three-step samples: reward {m_(ut, 'p_reward'):.2f} to "
     f"{m_(uag, 'p_reward'):.2f}, while held-out accuracy falls from {pct(ut):.0f} to {pct(uag):.0f} percent and FID "
     f"rises from {m_(ut, 'fid_all10'):.0f} to {m_(uag, 'fid_all10'):.0f}. That is reward hacking. With the conditional model, reward gains come "
     "with real gains in accuracy and FID. So every reward gain must be checked against a held-out judge and "
     "FID, and a weakly aligned reward needs a proximity term."),
    ("Takeaways", 1.0,
     "What we can claim: the schedule matters a lot at a few steps; a PPO controller matches the best "
     "fixed schedule at the same budget, without seeing the judge, and at a high step cost splits its steps by class; the denoiser's estimate is not a useful early reward while an ODE-endpoint "
     "estimate is; dense and terminal reward reach the same optimum; and a misaligned reward gets gamed. What we "
     "cannot claim yet: anything about a trained CTM, dense rewards actually helping, large gains over a good fixed "
     "schedule, wall-clock gains, or gamma being useful."),
    ("Plan", 1.0,
     "The plan. Week 1: wrap the official CIFAR-10 CTM checkpoint in the same interface. Week 2: repeat the "
     "reliability study and dense versus terminal on CTM, where we expect the clean estimate to be informative "
     "early. Weeks 3 and 4: the controller on CTM against all fixed schedules, also in wall-clock time. Weeks 5 "
     "and 6: RL fine-tuning of the generator with LoRA and a proximity term. Week 7: full evaluation and report."),
    ("Questions", 0.4, "Thank you. We are happy to take questions."),
]
NOTES += [
    ("Diffusion", 1.0,
     "We start from diffusion models. Training is simple: take an image, add Gaussian noise of strength sigma, and "
     "teach a network D to recover the clean image. Its guess is what we call x-hat-zero. To generate, we start "
     "from pure noise at sigma 80 and follow the probability-flow ODE down to zero, which only needs the denoiser. "
     "The bottom row shows such a path. The catch is cost: every evaluation of the network is one call, and solving "
     "the ODE accurately takes many, 35 for EDM on CIFAR-10."),
    ("Cost of speed", 0.8,
     "What if we take fewer, bigger steps? One sampler step guesses the clean image and moves toward it. With one "
     "call, the guess is the average of every image that fits the noise, a blur, and a held-out classifier finds "
     f"the class {100 * best_fixed(1)['acc_eval']:.0f} percent of the time. With three calls it is "
     f"{100 * best_fixed(3)['acc_eval']:.0f}, with ten {100 * best_fixed(10)['acc_eval']:.0f}. There are two ways "
     "out: a network that can jump far accurately, and choosing the jumps well. Our project combines them."),
    ("Consistency models", 0.8,
     "Consistency models take the first route. They learn a function f that maps any point of an ODE path "
     "straight to its end, so one call from noise gives an image. For more steps they denoise fully, add fresh "
     "noise and denoise again. But re-noising throws the path away, extra steps help little, and the model cannot "
     "stop at an intermediate noise level, so there is no step to choose."),
    ("CTM", 1.0,
     "Consistency trajectory models fix this. One network G jumps from any time t to any earlier time s. Jumping "
     "to zero is a consistency model; a tiny jump is a diffusion step. The gamma knob decides how much fresh "
     "noise to add after a jump. Two things matter for us: every state comes with a sharp, cheap guess of the "
     "final image, x-hat-zero equals G of x-t, t, zero; and the sampler has real decisions: where to jump and "
     "how much to re-noise."),
    ("RL and our idea", 0.9,
     "Who makes these decisions today? Usually a fixed rule: EDM's schedule, or one schedule optimised for a "
     "model, as in Align Your Steps, the same for every image. RL has been used for diffusion, but mainly to "
     "fine-tune the generator's weights with a reward on the final image, as in DDPO and DPOK. In language models, "
     "process rewards that score each step help credit assignment. Our idea combines these: keep the generator "
     "fixed, learn a small policy that picks every jump, and reward every step by how good the current guess "
     "looks."),
    ("MDP", 1.1,
     "Formally, sampling is an MDP. The state is the noisy image, its noise level and the target class. The "
     "action is how many noise levels to skip, and optionally gamma. The transition is one network call, and the "
     "episode ends at sigma zero after K calls, which is the NFE. The terminal reward is the classifier's "
     "probability of the target class on the final image minus eta per call. Our dense, or process, reward "
     "instead pays every step the change in the score of the current guess x-hat-zero."),
    ("Shaping and RQs", 1.0,
     "Why is the dense reward safe? Add it up along a path and the score terms cancel in pairs: what is left is "
     "the final score minus the score of the start, and no action changes the start. That is potential-based "
     "shaping, so both rewards have the same best policy. The dense one can only make learning faster or more "
     "stable, and only if the score of x-hat-zero is informative early. That gives our four questions: "
     "reliability, dense versus terminal, learned versus fixed schedules, and reward hacking."),
    ("Related work I", 0.0,
     "Backup. Diffusion and few-step generation: DDPM, the probability-flow ODE, DDIM, EDM, DPM-Solver, "
     "progressive distillation, consistency models and CTM, and how each relates to our setup."),
    ("Related work II", 0.0,
     "Backup. Schedule search (Watson et al., Align Your Steps), RL for diffusion (DDPO, DPOK, ReFL and DRaFT, "
     "Diffusion-DPO), process rewards, potential-based shaping, reward over-optimisation, and PPO with GAE."),
    ("Follow-up", 1.5,
     "Three follow-up experiments. First: where does the learned policy's gain come from? We picked the best "
     "fixed schedule on one set of samples and scored it on another, once for all classes, once per class, and "
     "once per image after the fact. A schedule per class adds almost nothing from three calls on. Then we "
     "shuffled the learned policy's own schedules between images on the same noise. Within a class, accuracy "
     "does not change; across classes, it drops by up to two points. So the policy adapts per class, not per "
     "image, and that per-class adaptation is worth about as little as the table says. "
     "The per-image column is an optimistic ceiling: it picks the luckiest of many schedules for each image. "
     "Second: a better dense reward. Instead of scoring the one-call guess x-hat-zero, we score a four-jump ODE "
     "estimate of the final image. Early in sampling it agrees with the final class twice as often. It removes "
     "the collapse we saw with the plain dense reward and has the lowest advantage spread, but it converges more "
     "slowly at the high step cost and costs three extra calls per training step. It ties the terminal reward; it "
     "does not beat it. Third: a finer grid of 37 noise levels instead of 10. Fixed schedules gain only at two "
     "calls, where an even split of the grid beats the best 10-level pair by 12 points; from three calls on, the "
     "best 10-level schedule stays ahead. The learned policy uses the finer grid to buy quality with more calls: "
     "about 96 and a half percent and FID 21 at 8 calls, better than the best fixed mix at that budget in both "
     "accuracy and FID. One run at the high step cost is clearly worse, "
     "so the finer action space is also harder to learn."),
    ("Robustness", 1.5,
     "Two checks on how far these results hold. Left: every learned policy and its alternatives on the same "
     "starting noise, so the columns differ only in the schedule. Giving each image the schedule the policy chose "
     "for another image of the same class changes nothing, so within a class the variation is the policy's "
     "sampling noise. Giving it a schedule from another class costs up to two points, so the class information "
     "is real. Against the best fixed schedule on the same noise, the 10-level policies tie; the star marks "
     "significance. The one clear win is the 37-level policy at eta 0.01, plus 1.3 and plus 1.5 points. The "
     "controller itself is free: 0.2 percent of a network call. Right: we swapped the classifiers, training with "
     "the ViT as reward and judging with the ResNet. The ViT is confident early, so the controller stops at about "
     "three calls, and the ResNet judges it at or below the best fixed mix. So the learned schedule is fitted to "
     "its reward, and our tie with fixed schedules holds for our reward and judge, not for any pair."),
    ("Key equations", 0.0,
     "Backup. The PPO objective, the GAE advantage, the Karras noise levels and FID, each with a one-line reading."),
]
BACKUP = {"Related work I", "Related work II", "Key equations", "Samples"}
NB = {k: (k, 0.0 if k in BACKUP else t, n) for k, t, n in NOTES}
ORDER = ["Title", "Diffusion", "Cost of speed", "Consistency models", "CTM", "All fixed schedules", "RL and our idea",
         "MDP", "Shaping and RQs", "Setup", "RQ1: reliability", "RQ3: learned vs fixed", "Ablation",
         "RQ2: dense vs terminal", "Examples: fixed vs learned", "Examples: a learned rollout",
         "Examples: failure modes", "RQ4: reward hacking", "Follow-up", "Robustness", "Takeaways", "Plan", "Questions", "Related work I",
         "Related work II", "Key equations", "Samples"]
ORDER = [k for k in ORDER if k in NB]  # the example slides exist only with their data
ORDER = [k for k in ORDER if k != "Follow-up" or FU]
ORDER = [k for k in ORDER if k != "Robustness" or (FU and FU.get("informed") and FU.get("swap", {}).get("1e-1"))]
NOTES = [NB[k] for k in ORDER]
NUM = {k: i for i, k in enumerate(ORDER, 1)}
assert len(NOTES) == len(prs.slides), (len(NOTES), len(prs.slides))
for slide, (_, _, note) in zip(prs.slides, NOTES):
    slide.notes_slide.notes_text_frame.text = note

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))

# ---- presenter script ----
QA = [
    ("Why EDM and not a CTM already?",
     "EDM is the teacher CTM is distilled from, its checkpoints are public, and it lets us test the controller, "
     "the reward and the evaluation on a strong generator. The controller only calls the jump G(x_t, t, s) and the "
     "clean estimate, so moving to CTM changes one class. RQ1 shows why the move matters: a CTM's clean estimate "
     "is far more informative early than EDM's denoiser."),
    ("Your fixed-schedule FIDs (~22 at 10 steps) are far above EDM's published 1.8. Why?",
     "We use 10 first-order (Euler) steps, not EDM's 35-call Heun sampler, and FID on 5,000 images of 5 classes "
     "against those classes, which is biased upwards compared with FID-50k. All methods are measured the same way."),
    ("So the controller does not beat a good fixed schedule?",
     "On EDM, no: it ties. One schedule shape (a big first jump, then small steps) works for almost every image, so "
     "there is little to adapt. Finding that shape took us an exhaustive search over "
     f"{len(SCREEN)} schedules scored with the held-out judge; the controller finds it from the reward alone. "
     "Adaptivity should matter more on CTM, whose jumps can be long and whose errors depend on the image, and for "
     "rewards that differ more between images. Our follow-ups show that the policy adapts per class, and that "
     "a separate schedule per class is worth at most about one point."),
    ("Why does gamma do nothing?",
     "With a deterministic teacher and our step set, re-noising neither helps nor hurts the classifier score "
     "much, so the gradient on gamma is close to zero and the policy keeps its initial value. In CTM, gamma "
     "is part of the sampler's own design and its jumps are much longer, so we will test it again there."),
    ("Why does the dense reward not help, when the theory says it lowers variance?",
     "Shaping keeps the optimum, and the variance gain needs an informative potential. RQ1 shows EDM's denoiser "
     "estimate has little class information until sigma about 1.5, so early dense terms are mostly noise. With a "
     "CTM's ODE-endpoint estimate the potential is informative from the start. We tested a stand-in: scoring a "
     "4-jump ODE estimate instead of x-hat-zero. It removed the collapses and lowered the advantage spread, but "
     "final quality only tied the terminal reward. On CTM that estimate costs one call instead of four."),
    ("What happened to the runs that stopped early?",
     "Two runs at the high step costs (2.6 calls at eta 0.1, one call at eta 0.15) settled on short schedules and "
     "stayed there, while their sibling seeds found 4 or 2 calls. Both used the dense reward: early dense terms are "
     "mostly noise, so next to a large step cost, stopping looks attractive. They are local optima of the cost "
     "trade-off; we report them in the means instead of dropping them. With the 4-jump look-ahead reward, no "
     "run stopped early while its sibling seeds went on (0 of 9)."),
    ("The learned schedules differ per image. Is that informed, or just the policy's sampling noise?",
     "Mostly sampling noise within a class. We gave each image another image's learned schedule on the same "
     "noise: within the same class accuracy did not change (about 0 plus or minus half a point), across classes "
     "it fell by up to two points. Greedy and stochastic policies score the same. So the policy is informed about "
     "the class, not about the individual image."),
    ("Is the difference to the fixed schedule significant?",
     "We tested it on the same starting noise, 2,500 images per seed, with an exact sign test. On the 10-level "
     "grid, no: every run is within about one point of the best fixed schedule, and only one seed is significant. "
     "On the 37-level grid at eta 0.01, yes: plus 1.3 and plus 1.5 points over the best fixed 8-call schedule, "
     "p below 0.01, with a better FID."),
    ("Does the result depend on which classifier is the reward?",
     "Yes. With the ViT as reward and the ResNet as judge, the controller stops after about three calls, because "
     "the ViT is already confident there, and the ResNet puts it at or below the best fixed mix, six points "
     "below at eta 0.1. The learned schedule is fitted to its reward; the tie we report holds for our pair."),
    ("Why a held-out ViT?",
     "So the controller cannot over-fit the judge. It catches over-fitting to the ResNet, but not off-manifold "
     "images, which is why we also report FID and precision."),
    ("Can you run a real CTM on your hardware?",
     "Yes for CIFAR-10: the network has the same size as EDM's (about 56M parameters). EDM sampling with the "
     "controller already runs on our 11 GB RTX 2080 Ti cards; LoRA fine-tuning fits too."),
]
with open(ROOT / "presentation" / "presenter_script.md", "w") as fh:
    total = sum(t for _, t, _ in NOTES)
    fh.write("# RL-CTM midterm — presenter script\n\n")
    n_main = NUM["Questions"]
    fh.write(f"Slides: `presentation/RL-CTM_midterm.pdf` ({n_main} slides in the talk, then {len(NOTES) - n_main} "
             f"backup slides). Planned length: about {total:.0f} minutes. The same text is in the PowerPoint speaker "
             "notes.\n\n")
    n = NUM
    fh.write(f"**If you have only 15 minutes:** give the background (slides {n['Diffusion']}–{n['RL and our idea']}) "
             f"in about 4 minutes, skip slide {n['Cost of speed']} (say its one line on slide {n['Diffusion']}), "
             f"slide {n['Ablation']} (ablation) and slide {n['RQ2: dense vs terminal']} (learning curves; give the "
             f"one-line result on slide {n['RQ3: learned vs fixed']}), and slide "
             f"{n.get('Examples: a learned rollout', '–')} (one rollout)"
             + (f", and on slides {n['Follow-up']}–{n['Robustness']} (follow-ups, robustness) read only the titles"
                if "Robustness" in n else
                f", and on slide {n['Follow-up']} (follow-ups) read only the title" if "Follow-up" in n else "")
             + ".\n\n")
    fh.write(f"**Delivery tips:** tell the background as one story: diffusion is slow, consistency models are fast "
             f"but rigid, CTM can jump anywhere, so someone has to choose the jumps. Slide {n['RQ1: reliability']} "
             "(RQ1) carries the argument for CTM: point at the gap between the blue and orange lines at the left. "
             f"On slide {n['All fixed schedules']}, say the 3-call range once and slowly. On slide "
             f"{n['RQ3: learned vs fixed']}, point at the learned dots sitting on the grey line, and say that the grey "
             f"line was picked with the judge. On slide {n.get('Examples: fixed vs learned', '–')}, point at one "
             "fixed/learned pair and read both labels aloud. Keep the \"not supported\" column on slide "
             f"{n['Takeaways']} visible while answering questions. Slides {n['Related work I']}–{len(ORDER)} come after "
             "Questions: related work, key equations and a backup sample figure, shown only if asked.\n\n---\n\n")
    tcum = 0.0
    for i, (title, t, note) in enumerate(NOTES, 1):
        tcum += t
        timing = "backup, after Questions" if title in BACKUP else f"~{t:.1f} min (ends at ~{tcum:.1f} min)"
        fh.write(f"## Slide {i} — {title}  \n*{timing}*\n\n{note}\n\n")
    fh.write("---\n\n## Likely questions and short answers\n\n")
    for q, a in QA:
        fh.write(f"**Q: {q}**  \n{a}\n\n")
print("wrote presenter_script.md")
