"""Draw model A (Conformer-lite CTC) with the tensor shapes and the output of one real clip.

    python scripts/draw_model_a.py                  # docs/figures/model_a.svg and model_a.png
    python scripts/draw_model_a.py --label hello    # another validation clip

Needs the model A checkpoint and data/processed/validation.npz (both outside git).
The PNG is rendered with headless Google Chrome when it is installed.
"""
import argparse
import html
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fingercoach.data import fsboard, preprocess  # noqa: E402
from fingercoach.models import load_model  # noqa: E402

CHECKPOINT = os.path.join(ROOT, "runs", "kaggle", "conformer-30ep", "run", "best.pt")
DATA = os.path.join(ROOT, "data", "processed", "validation.npz")
OUT = os.path.join(ROOT, "docs", "figures", "model_a")
CHROMES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium"]

W, H = 2000, 1712
SANS = "-apple-system, Helvetica Neue, Arial, sans-serif"
MONO = "SF Mono, Menlo, monospace"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
RULE, PLANE = "#e1e0d9", "#f9f9f7"
HUES = dict(linear="#2a78d6", conv="#1baf7a", attn="#6250d6", ff="#eb6834", op="#898781", act="#898781", block=INK)
RAMP = ["#f3f6fa", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # probability 0 -> 1
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def tint(color, alpha):
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c * alpha + 255 * (1 - alpha)):02x}" for c in rgb)


def fill_of(kind):
    if kind in ("act", "block"):
        return "#ffffff"
    return "#f3f2ef" if kind == "op" else tint(HUES[kind], 0.13)


def ramp(p):
    """Probability in [0, 1] -> color, interpolating the sequential blue ramp."""
    pos = min(max(p, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(pos), len(RAMP) - 2)
    a, b = ([int(c[k:k + 2], 16) for k in (1, 3, 5)] for c in RAMP[i:i + 2])
    return "#" + "".join(f"{round(x + (y - x) * (pos - i)):02x}" for x, y in zip(a, b))


def attrs(**kw):
    return " ".join(f'{k.rstrip("_").replace("_", "-")}="{v}"' for k, v in kw.items() if v is not None)


class Svg:
    def __init__(self, width, height):
        self.width, self.height, self.parts = width, height, []

    def rect(self, x, y, w, h, fill="none", stroke=None, sw=1.5, rx=8, dash=None):
        self.parts.append(f"<rect {attrs(x=x, y=y, width=w, height=h, rx=rx, fill=fill, stroke=stroke, stroke_width=sw if stroke else None, stroke_dasharray=dash)}/>")

    def text(self, x, y, content, size=14, weight=None, fill=INK, anchor=None, mono=False, spacing=None, rotate=None):
        spans = [(content, {})] if isinstance(content, str) else content
        inner = "".join(f"<tspan {attrs(**style)}>{html.escape(s, quote=False)}</tspan>" if style
                        else html.escape(s, quote=False) for s, style in spans)
        transform = f"rotate({rotate} {x} {y})" if rotate else None
        self.parts.append(f"<text xml:space=\"preserve\" {attrs(x=x, y=y, font_size=size, font_weight=weight, fill=fill, text_anchor=anchor, font_family=MONO if mono else None, letter_spacing=spacing, transform=transform)}>{inner}</text>")

    def line(self, x1, y1, x2, y2, color=INK2, sw=1.5, arrow=False, dash=None):
        self.parts.append(f"<line {attrs(x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=sw, stroke_dasharray=dash, marker_end='url(#arrow)' if arrow else None)}/>")

    def path(self, d, color=INK2, sw=1.5, arrow=False, fill="none"):
        self.parts.append(f"<path {attrs(d=d, stroke=color, stroke_width=sw, fill=fill, stroke_linejoin='round', marker_end='url(#arrow)' if arrow else None)}/>")

    def circle(self, cx, cy, r, fill="#ffffff", stroke=INK2, sw=1.5):
        self.parts.append(f"<circle {attrs(cx=cx, cy=cy, r=r, fill=fill, stroke=stroke, stroke_width=sw if stroke else None)}/>")

    def render(self):
        stops = "".join(f'<stop offset="{i / (len(RAMP) - 1):.3f}" stop-color="{c}"/>' for i, c in enumerate(RAMP))
        defs = ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" fill="{INK2}"/></marker>'
                f'<linearGradient id="ramp">{stops}</linearGradient></defs>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
                f'viewBox="0 0 {self.width} {self.height}" font-family="{SANS}">{defs}'
                f'<rect width="100%" height="100%" fill="#ffffff"/>' + "".join(self.parts) + "</svg>\n")


def lines_in(svg, cx, cy, lines, size=14, gap=17, first_bold=False, mono_rest=False):
    """Center a few lines of text on (cx, cy)."""
    y = cy - (len(lines) - 1) * gap / 2 + size * 0.36
    for i, s in enumerate(lines):
        svg.text(cx, y + i * gap, s, size=size, anchor="middle", weight=700 if first_bold and i == 0 else None,
                 fill=INK if i == 0 else INK2, mono=mono_rest and i > 0)


def plus(svg, cx, cy, r=11):
    svg.circle(cx, cy, r)
    svg.line(cx - r + 4, cy, cx + r - 4, cy, sw=1.6)
    svg.line(cx, cy - r + 4, cx, cy + r - 4, sw=1.6)


def chips(svg, x, y, width, height, spec, gap=18):
    """A left-to-right chain of operations: spec = [(lines, kind, weight), ...]."""
    total = sum(w for _, _, w in spec)
    unit = (width - gap * (len(spec) - 1)) / total
    for i, (text, kind, weight) in enumerate(spec):
        w = unit * weight
        svg.rect(round(x, 1), y, round(w, 1), height, fill=fill_of(kind), stroke=HUES[kind], sw=1.3, rx=7,
                 dash="4 3" if kind == "op" and text[0].startswith("×") else None)
        lines_in(svg, x + w / 2, y + height / 2, text, size=13.5)
        if i < len(spec) - 1:
            svg.line(x + w + 2, y + height / 2, x + w + gap - 2, y + height / 2, arrow=True, sw=1.3)
        x += w + gap


def skeleton(svg, points, cx, cy, scale):
    center = (points.min(0) + points.max(0)) / 2
    p = (points - center) * scale + [cx, cy]
    d = " ".join(f"M{p[a, 0]:.1f},{p[a, 1]:.1f} L{p[b, 0]:.1f},{p[b, 1]:.1f}" for a, b in BONES)
    svg.parts.append(f'<path d="{d}" stroke="{INK2}" stroke-width="2.2" stroke-linecap="round" fill="none"/>')
    for x, y in p:
        svg.circle(round(x, 1), round(y, 1), 2.3, stroke=INK2, sw=1.1)


def run_example(label):
    model, tokens, _ = load_model(CHECKPOINT)
    model.eval()
    split = fsboard.ProcessedSplit(DATA)
    labels = [str(s) for s in split.data["labels"]]
    if label not in labels:
        raise SystemExit(f"No validation clip labeled {label!r}.")
    clip = split[labels.index(label)]
    features = torch.tensor(preprocess.featurize(clip["landmarks"]))[None]
    with torch.no_grad():
        log_probs, out_lengths = model(features, torch.tensor([features.shape[1]]))
    probs = log_probs[0, :int(out_lengths[0])].exp().numpy()
    times = clip["times"] - clip["times"][0]
    params = {name: sum(p.numel() for p in module.parameters()) for name, module in
              [("proj", model.proj), ("front", model.front[0]), ("block", model.blocks[0]), ("head", model.head),
               ("ff", model.blocks[0].ff1), ("attn", model.blocks[0].attn), ("conv", model.blocks[0].conv)]}
    params["total"] = sum(p.numel() for p in model.parameters())
    return dict(label=label, tokens=tokens, probs=probs, landmarks=clip["landmarks"], times=times,
                frames=features.shape[1], steps=probs.shape[0], stride=model.ctc_stride, depth=len(model.blocks),
                heads=model.heads, dim=model.head.in_features, vocab=model.vocab_size, params=params)


def k(n):
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.1f} K"


# ---- building blocks, shared with scripts/draw_model_b.py

AX, AW, BH = 60, 350, 58  # forward-pass column: x, box width, box height


def header(svg, title, subtitle, legend, sections):
    """Title, subtitle, colour legend (top right) and the three column headings."""
    svg.text(60, 58, title, size=30, weight=700)
    svg.text(60, 92, subtitle, size=17, fill=INK2)
    x = 1940
    for kind, name in reversed(legend):
        x -= len(name) * 7.6 + 46
        svg.rect(x, 64, 16, 16, fill=fill_of(kind), stroke=HUES[kind], sw=1.3, rx=4)
        svg.text(x + 24, 77, name, size=14, fill=INK2)
    for x, s in zip((60, 620, 1190), sections):
        svg.text(x, 136, s, size=13, weight=700, fill=MUTED, spacing=1.2)


def forward_column(svg, stages, code_label):
    """Left column: nine stages (title, detail, kind, parameters, output shape). Returns each box's y."""
    ax, aw, bh = AX, AW, BH
    cx = ax + aw // 2
    gaps = [40, 92, 40, 40, 40, 40, 40, 40]
    ys = [172]
    for g in gaps:
        ys.append(ys[-1] + bh + g)
    svg.rect(40, ys[0] - 22, 550, ys[1] + bh + 14 - (ys[0] - 22), stroke=MUTED, sw=1.2, rx=12, dash="6 5")
    svg.rect(40, ys[2] - 22, 550, ys[8] + bh + 14 - (ys[2] - 22), stroke=MUTED, sw=1.2, rx=12, dash="6 5")
    for y, s in [(ys[0] - 22, "preprocess.py · NumPy"), (ys[2] - 22, code_label)]:
        svg.rect(cx + 8, y - 10, len(s) * 7.4 + 16, 20, fill="#ffffff", rx=0)  # right of the arrow
        svg.text(cx + 16, y + 5, s, size=13, weight=700, fill=MUTED)
    for i, (title, detail, kind, n, shape) in enumerate(stages):
        y = ys[i]
        svg.rect(ax, y, aw, bh, fill=fill_of(kind), stroke=HUES[kind], sw=2 if kind == "block" else 1.5)
        svg.text(ax + 16, y + 25, title, size=17, weight=700)
        if n:
            svg.text(ax + aw - 14, y + 25, k(n), size=14, fill=MUTED, anchor="end")
        svg.text(ax + 16, y + 46, detail, size=14, fill=INK2)
        end = ys[i + 1] if i + 1 < len(ys) else 1124
        svg.line(cx, y + bh, cx, end, arrow=True)
        label_y = y + bh + (40 if i == 1 else 25) if i + 1 < len(ys) else y + bh + 38
        svg.text(cx + 14, label_y, shape, size=14, mono=True, fill=INK2)
    return ys


def subpanels(svg, panels):
    """Right column: four panels (name, kind, parameters, chips spec, notes[, code label, default "class <name>"])."""
    cx0, cw, ch, cg = 1190, 760, 219, 18
    for i, panel in enumerate(panels):
        name, kind, n, spec, notes = panel[:5]
        code = panel[5] if len(panel) > 5 else "class " + name
        y = 150 + i * (ch + cg)
        svg.rect(cx0, y, cw, ch, fill=PLANE, stroke=RULE, sw=1.2, rx=12)
        svg.rect(cx0 + 20, y + 22, 15, 15, fill=fill_of(kind), stroke=HUES[kind], sw=1.3, rx=4)
        svg.text(cx0 + 44, y + 35, [(name, {"font_weight": 700}),
                                    ("   " + code, {"font_family": MONO, "font_size": 13, "fill": MUTED})], size=18)
        svg.text(cx0 + cw - 20, y + 35, n, size=14, fill=MUTED, anchor="end")
        chips(svg, cx0 + 20, y + 56, cw - 40, 70, spec)
        for j, s in enumerate(notes):
            svg.text(cx0 + 20, y + 156 + 22 * j, s, size=14, fill=INK2)


def draw(ex):
    T, S, D, V = ex["frames"], ex["steps"], ex["dim"], ex["vocab"]
    hd, par = D // ex["heads"], ex["params"]
    fps = (T - 1) / ex["times"][-1]
    svg = Svg(W, H)
    header(svg, "Model A: Conformer-lite CTC recognizer",
           f"Tensor shapes for one validation clip, “{ex['label']}”: {T} frames ({ex['times'][-1]:.1f} s "
           f"at {fps:.0f} fps) → {S} output steps · {par['total']:,} parameters",
           [("linear", "Linear"), ("conv", "Convolution"), ("attn", "Attention"), ("ff", "Feed-forward"),
            ("op", "Norm, mask, data op")],
           ["FORWARD PASS", "ZOOM: ONE CONFORMER BLOCK", "ZOOM: EACH SUB-LAYER"])

    # ---- column A: the forward pass
    stages = [
        ("Hand landmarks", "MediaPipe, 21 × (x, y), in palm units", "op", None, f"[{T}, 21, 2]"),
        ("featurize", "vs. wrist 40 + wrist 2 + frame deltas 42", "op", None, f"[1, {T}, 84]"),
        ("normalize", "train-set mean / std, zero the padding", "op", None, f"[1, {T}, 84] + mask [1, {T}, 1]"),
        (f"Linear 84 → {D}", "input projection", "linear", par["proj"], f"[1, {T}, {D}]"),
        ("ConvBlock", "depthwise conv k = 11 + MLP, full frame rate", "conv", par["front"], f"[1, {T}, {D}]"),
        (f"Subsample × {ex['stride']}", f"x[:, ::{ex['stride']}]: {T} → ⌈{T} / {ex['stride']}⌉ = {S} steps", "op",
         None, f"[1, {S}, {D}]"),
        ("ConvBlock", "same block at half rate: ±10 frames", "conv", par["front"], f"[1, {S}, {D}]"),
        (f"Conformer block × {ex['depth']}", "½ FFN → attention → conv → ½ FFN", "block",
         ex["depth"] * par["block"], f"[1, {S}, {D}]"),
        (f"Linear {D} → {V} + log_softmax", f"CTC head: blank + {V - 1} characters", "linear", par["head"],
         f"[1, {S}, {V}] log-probs"),
    ]
    ys = forward_column(svg, stages, "ConformerCTC.forward · PyTorch")

    # ---- column B: one Conformer block
    bx, by, bw, bhh = 620, 150, 530, 930
    svg.rect(bx, by, bw, bhh, fill=PLANE, stroke=RULE, sw=1.2, rx=12)
    seven = ys[7]
    svg.line(AX + AW, seven, bx, by, color=MUTED, sw=1.1, dash="5 4")
    svg.line(AX + AW, seven + BH, bx, by + bhh, color=MUTED, sw=1.1, dash="5 4")
    svg.text(bx + 22, by + 38, "Conformer block", size=20, weight=700)
    svg.text(bx + bw - 22, by + 38, f"{par['block']:,} parameters each", size=14, fill=MUTED, anchor="end")
    svg.text(bx + 22, by + 62, "class ConformerBlock", size=13, fill=MUTED, mono=True)
    mx, sx, sub_w = 870, 700, 260
    svg.text(mx, 238, f"x  [1, {S}, {D}]", size=14, mono=True, fill=INK2, anchor="middle")
    subs = [("½ FeedForward", f"per-step MLP, {D} → {3 * D} → {D}", "ff", True),
            ("Multi-head self-attention", f"{ex['heads']} heads × {hd} dims: global context", "attn", False),
            ("Convolution module", "depthwise conv k = 15: local context", "conv", False),
            ("½ FeedForward", f"per-step MLP, {D} → {3 * D} → {D}", "ff", True)]
    svg.line(mx, 246, mx, 262)
    for i, (title, detail, kind, half) in enumerate(subs):
        yb = 262 + 150 * i
        svg.circle(mx, yb, 3.5, fill=INK2, stroke=None)
        svg.line(mx, yb, mx, yb + 22, arrow=True)
        svg.rect(mx - sub_w // 2, yb + 22, sub_w, 56, fill=fill_of(kind), stroke=HUES[kind])
        svg.text(mx, yb + 46, title, size=16, weight=700, anchor="middle")
        svg.text(mx, yb + 66, detail, size=13.5, fill=INK2, anchor="middle")
        svg.line(mx, yb + 78, mx, yb + 97, arrow=True)
        if half:
            svg.text(mx + 12, yb + 93, "× ½", size=14, weight=700, fill=INK2)
        plus(svg, mx, yb + 108)
        svg.path(f"M{mx},{yb} H{sx} V{yb + 108} H{mx - 13}", color=MUTED, arrow=True)
        if i == 0:
            svg.text(sx - 8, yb + 54, "residual: x + f(x)", size=12.5, fill=MUTED, anchor="middle", rotate=-90)
        if i < 3:
            svg.line(mx, yb + 119, mx, yb + 150)
    att = 262 + 150 + 50
    svg.rect(1018, att - 36, 118, 72, fill=fill_of("attn"), stroke=HUES["attn"], sw=1.3, rx=7)
    lines_in(svg, 1077, att, ["RoPE tables", "cos, sin", f"[{S}, {hd // 2}]"], size=13.5, first_bold=True,
             mono_rest=True)
    svg.line(1018, att, 1003, att, arrow=True, sw=1.3)
    last = 262 + 450 + 119
    svg.line(mx, last, mx, 850, arrow=True)
    svg.rect(mx - sub_w // 2, 850, sub_w, 52, fill=fill_of("op"), stroke=HUES["op"])
    svg.text(mx, 872, "LayerNorm, × mask", size=16, weight=700, anchor="middle")
    svg.text(mx, 891, "padded steps stay exactly 0", size=13.5, fill=INK2, anchor="middle")
    svg.line(mx, 902, mx, 938, arrow=True)
    svg.text(mx, 958, f"[1, {S}, {D}] → next block, or the CTC head", size=14, mono=True, fill=INK2,
             anchor="middle")
    for j, s in enumerate(["Residual: each sub-layer adds a correction to x, which keeps",
                           "a deep stack trainable. Pre-norm: each sub-layer normalizes its",
                           "own input (the LayerNorm inside every box on the right)."]):
        svg.text(bx + 22, 1012 + 22 * j, s, size=14, fill=INK2)

    # ---- column C: inside each sub-layer
    panels = [
        ("FeedForward", "ff", f"{par['ff']:,} parameters, 2 per block",
         [(["LayerNorm"], "op", 1), (["Linear", f"{D} → {3 * D}"], "linear", 1), (["SiLU"], "act", 1),
          (["Linear", f"{3 * D} → {D}"], "linear", 1)],
         ["Each step on its own: changes the features, never mixes time steps.",
          "The block uses two, each added at half weight (“macaron” layout)."]),
        ("SelfAttention", "attn", f"{par['attn']:,} parameters",
         [(["LayerNorm"], "op", 1), (["Linear", f"{D} → {3 * D}", "q, k, v"], "linear", 1),
          (["split heads", f"{ex['heads']} × {hd}"], "op", 1), (["rotate q, k", "RoPE"], "attn", 1),
          (["softmax(q·kᵀ/√" + str(hd) + ")·v", f"{S} × {S} per head"], "attn", 1.75),
          (["concat heads", f"Linear {D} → {D}"], "linear", 1.35)],
         ["Every step weighs every real step of the clip; padded keys are masked out.",
          "Rotating q and k makes each score depend only on the distance between steps.",
          f"The cos / sin tables are computed once per clip and shared by all {ex['depth']} blocks."]),
        ("ConvModule", "conv", f"{par['conv']:,} parameters",
         [(["LayerNorm"], "op", 1), (["Linear", f"{D} → {2 * D}"], "linear", 1),
          (["GLU", f"{2 * D} → {D}"], "act", 1), (["× mask"], "op", 0.8),
          (["depthwise", "conv k = 15"], "conv", 1.1), (["LayerNorm", "+ SiLU"], "op", 1),
          (["Linear", f"{D} → {D}"], "linear", 1)],
         [f"GLU = values × sigmoid(gates). Depthwise: one 15-tap filter per channel ({15 * D:,} weights, not {15 * D * D:,}).",
          "k = 15 steps ≈ ±0.47 s, about one letter and its transitions.",
          "Padding is zeroed before the conv; LayerNorm replaces the original BatchNorm."]),
        ("ConvBlock", "conv", f"{par['front']:,} parameters, front end",
         [(["LayerNorm"], "op", 1), (["× mask"], "op", 0.8), (["depthwise", "conv k = 11"], "conv", 1.1),
          (["Linear", f"{D} → {2 * D}"], "linear", 1), (["GELU"], "act", 0.8),
          (["Linear", f"{2 * D} → {D}"], "linear", 1), (["+ x, × mask", "residual"], "op", 1.1)],
         ["Used twice: at the full frame rate, then after subsampling.",
          "Conv and MLP share one residual; no gate and no second LayerNorm (compare ConvModule)."]),
    ]
    subpanels(svg, panels)
    decoded = output_panel(svg, ex, temperature=2)
    return svg.render(), decoded


def output_panel(svg, ex, temperature):
    """Bottom panel: per-step token probabilities for the example clip, the hand at each letter, the decode."""
    S, V = ex["steps"], ex["vocab"]
    fps = (ex["frames"] - 1) / ex["times"][-1]
    py0 = 1124
    svg.rect(40, py0, 1920, H - 36 - py0, fill=PLANE, stroke=RULE, sw=1.2, rx=12)
    svg.text(64, py0 + 36, [("Output for the example clip", {"font_weight": 700}),
                            ("    probability of each token at each output step (exp of the log-probs); "
                             f"blank and {len(set(ex['label']) - {' '})} letters shown, "
                             f"the other {V - 1 - len(set(ex['label']) - {' '})} tokens summed",
                             {"font_size": 14, "fill": INK2})], size=19)
    probs, tokens = ex["probs"], ex["tokens"]
    letters = list(dict.fromkeys(c for c in ex["label"] if c != " "))
    ids = [tokens.index(c) for c in letters]
    rows = [("blank", probs[:, 0])] + [(c, probs[:, i]) for c, i in zip(letters, ids)]
    rows.append((f"other {V - 1 - len(ids)}", 1 - probs[:, [0] + ids].sum(1)))
    hx, cell, rh, top = 215, min(38, 1400 // S), 26, py0 + 202
    best = probs.argmax(1)
    peaks = []  # (token id, step) at the most confident step of each run of the same non-blank argmax
    for s in range(S):
        if best[s] and (s == 0 or best[s] != best[s - 1]):
            peaks.append([best[s], s])
        elif best[s] and probs[s, best[s]] > probs[peaks[-1][1], best[s]]:
            peaks[-1][1] = s
    frames = [ex["landmarks"][min(s * ex["stride"], len(ex["landmarks"]) - 1)] for _, s in peaks]
    extent = max(max(np.ptp(f[:, 0]), np.ptp(f[:, 1])) for f in frames)
    for (tok, s), pts in zip(peaks, frames):
        x = hx + (s + 0.5) * cell
        svg.text(x, py0 + 78, [(tokens[tok], {"font_weight": 700, "font_size": 15}),
                               (f"  frame {s * ex['stride']}", {"fill": MUTED})], size=12, anchor="middle")
        if not np.isnan(pts).any():
            skeleton(svg, np.asarray(pts, float), x, py0 + 136, 96 / extent)
        svg.line(x, py0 + 188, x, top - 3, color=MUTED, sw=1, dash="3 3")
    for j, s in enumerate(["Input hand pose at the most", "confident step of each letter",
                           f"(input frame = {ex['stride']} × output step)"]):
        svg.text(64, py0 + 112 + 21 * j, s, size=14, fill=INK2)
    for r, (name, values) in enumerate(rows):
        y = top + r * rh
        svg.text(hx - 12, y + 17, name, size=14, anchor="end", mono=len(name) == 1, fill=INK if len(name) == 1 else INK2)
        for s, p in enumerate(values):
            svg.rect(hx + s * cell + 1, y + 1, cell - 2, rh - 2, fill=ramp(float(p)), rx=3)
    axis = top + len(rows) * rh
    for s in range(0, S, 5):
        x = hx + (s + 0.5) * cell
        svg.line(x, axis + 2, x, axis + 8, color=MUTED, sw=1)
        svg.text(x, axis + 24, str(s), size=12.5, mono=True, fill=MUTED, anchor="middle")
    svg.text(hx, axis + 48, f"output step  (1 step = {ex['stride']} input frames ≈ {1000 * ex['stride'] / fps:.0f} ms)",
             size=14, fill=INK2)
    svg.text(hx - 12, axis + 90, "argmax", size=14, fill=INK2, anchor="end")
    for s, t in enumerate(best):
        svg.text(hx + (s + 0.5) * cell, axis + 90, "·" if t == 0 else tokens[t], size=16, mono=True,
                 anchor="middle", weight=None if t == 0 else 700, fill=MUTED if t == 0 else INK)
    decoded = "".join(tokens[t] for i, t in enumerate(best) if t and (i == 0 or t != best[i - 1]))
    svg.text(hx - 12, axis + 136, "decode", size=14, fill=INK2, anchor="end")
    svg.text(hx, axis + 136, [("merge repeats, drop blanks (·)   →   ", {"fill": INK2}),
                              (decoded, {"font_weight": 700, "font_size": 26, "font_family": MONO, "fill": INK})],
             size=15)
    nx = 1690
    svg.text(nx, top + 14, "probability", size=14, weight=700)
    svg.rect(nx, top + 26, 240, 16, fill="url(#ramp)", rx=3)
    for f, s in [(0, "0"), (0.5, "0.5"), (1, "1")]:
        svg.text(nx + 240 * f, top + 62, s, size=12.5, mono=True, fill=MUTED, anchor="middle")
    first = peaks[0][1] if peaks else 0
    notes = [["Mostly blank: CTC needs the", "letters in order, not where", "each one starts."],
             [f"Steps 0–{first - 1}: blank before the", "hand starts spelling."],
             ["Peaks near 1.0: overconfident,", "so scoring divides the", f"log-probs by T = {temperature:g} first."]]
    y = top + 100
    for note in notes:
        for j, s in enumerate(note):
            svg.text(nx, y, ("• " if j == 0 else "   ") + s, size=14, fill=INK2)
            y += 21
        y += 10
    return decoded


def to_png(svg_path, png_path):
    chrome = next((c for c in CHROMES if shutil.which(c) or os.path.exists(c)), None)
    if chrome is None:
        print("Chrome not found: wrote the SVG only.")
        return False
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={W},{H}", f"--screenshot={png_path}", pathlib.Path(svg_path).as_uri()],
                   check=True, capture_output=True)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", default="havran", help="a validation clip's label")
    ap.add_argument("--out", default=OUT, help="output path without extension")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    example = run_example(args.label)
    svg, decoded = draw(example)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".svg", "w") as f:
        f.write(svg)
    png = to_png(args.out + ".svg", args.out + ".png")
    print(f"{args.label!r} decoded as {decoded!r}: wrote {args.out}.svg" + (" and .png" if png else ""))


if __name__ == "__main__":
    main()
