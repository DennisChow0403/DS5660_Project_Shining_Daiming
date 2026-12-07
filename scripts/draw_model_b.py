"""Draw model B (BiGRU CTC) and its streaming twin, laid out like model A's figure for comparison.

    python scripts/draw_model_b.py                  # docs/figures/model_b.svg and model_b.png
    python scripts/draw_model_b.py --label hello    # another validation clip

Same columns as scripts/draw_model_a.py: the forward pass, a zoom on the sequence encoder
(here the bidirectional GRU and the streaming twin), each sub-layer, and the output for the
same validation clip. Needs the final model B and streaming checkpoints (runs/kaggle/) and
data/processed/validation.npz. The PNG is rendered with headless Google Chrome when installed.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import draw_model_a as base  # noqa: E402
from draw_model_a import (AW, AX, BH, H, INK, INK2, MUTED, PLANE, ROOT, RULE, W, Svg, fill_of, forward_column,  # noqa: E402
                          header, output_panel, subpanels, to_png)

from fingercoach.ctc import greedy_decode  # noqa: E402
from fingercoach.data import fsboard, preprocess  # noqa: E402
from fingercoach.models import load_model  # noqa: E402

RUNS = os.path.join(ROOT, "runs", "kaggle")
CHECKPOINT = os.path.join(RUNS, "bigru-30ep-lr1e-3-temporal", "run", "best.pt")  # final model B
STREAMING = os.path.join(RUNS, "bigru-stream-30ep-lr1e-3", "run", "best.pt")
OUT = os.path.join(ROOT, "docs", "figures", "model_b")
base.HUES["gru"] = "#b83280"  # recurrence gets its own hue; the others are model A's
HUES = base.HUES
TEMPERATURE = 1.5  # model B's scoring temperature, fitted on validation (runs/kaggle/.../scoring/calibration.json)


def run_example(label):
    model, tokens, _ = load_model(CHECKPOINT)
    stream, _, _ = load_model(STREAMING)
    model.eval()
    stream.eval()
    split = fsboard.ProcessedSplit(base.DATA)
    labels = [str(s) for s in split.data["labels"]]
    if label not in labels:
        raise SystemExit(f"No validation clip labeled {label!r}.")
    clip = split[labels.index(label)]
    features = torch.tensor(preprocess.featurize(clip["landmarks"]))[None]
    lengths = torch.tensor([features.shape[1]])
    with torch.no_grad():
        log_probs, out_lengths = model(features, lengths)
        stream_lp, stream_lengths = stream(features, lengths)
    probs = log_probs[0, :int(out_lengths[0])].exp().numpy()
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    params = dict(proj=count(model.proj), front=count(model.front[0]), rnn=count(model.rnn),
                  head=count(model.norm) + count(model.head), total=count(model),
                  stream_total=count(stream), stream_front=count(stream.front[0]), stream_rnn=count(stream.rnn))
    return dict(label=label, tokens=tokens, probs=probs, landmarks=clip["landmarks"],
                times=clip["times"] - clip["times"][0], frames=features.shape[1], steps=probs.shape[0],
                stride=model.ctc_stride, dim=model.proj.out_features, vocab=model.vocab_size,
                hidden=model.rnn.hidden_size, layers=model.rnn.num_layers, stream_hidden=stream.rnn.hidden_size,
                stream_decoded=greedy_decode(stream_lp, stream_lengths, tokens)[0], params=params)


def unrolled(svg, top, steps, bidirectional, width):
    """A recurrent layer unrolled over output steps 0, 1, …, S−2, S−1: input row, GRU row(s), output row.

    Two directions sit side by side in each column (forward left, backward right) so that the
    vertical wires never cross a cell. Returns the y below the drawing.
    """
    cols = [(745, "0"), (832, "1"), (915, None), (998, str(steps - 2)), (1085, str(steps - 1))]
    out_y, back_y = top, top + 64
    fwd_y = top + (132 if bidirectional else 64)
    in_y = fwd_y + 78
    cw, chh, off = 56, 36, 17 if bidirectional else 0
    rows = [("output", out_y + 23), ("GRU →", fwd_y + 23), ("input", in_y + 4)]
    if bidirectional:
        rows.insert(1, ("GRU ←", back_y + 23))
    for name, y in rows:
        svg.text(642, y, name, size=13, mono=True, fill=MUTED)
    gru = dict(fill=fill_of("gru"), stroke=HUES["gru"], sw=1.4, rx=6)
    for i, (xc, step) in enumerate(cols):
        if step is None:  # the elided middle of the clip, still passing the state on
            for y in ([out_y, back_y, fwd_y] if bidirectional else [out_y, fwd_y]):
                svg.text(xc, y + 24, "…", size=20, anchor="middle", fill=MUTED)
            svg.text(xc, in_y + 4, "…", size=14, anchor="middle", fill=MUTED, mono=True)
            nxt = cols[i + 1][0]
            svg.line(xc + 12, fwd_y + chh / 2, nxt - off - cw / 2 - 2, fwd_y + chh / 2, arrow=True, sw=1.3,
                     color=HUES["gru"])
            if bidirectional:
                svg.line(nxt + off - cw / 2, back_y + chh / 2, xc + 14, back_y + chh / 2, arrow=True, sw=1.3,
                         color=HUES["gru"])
            continue
        svg.text(xc, in_y + 4, f"x{step}", size=14, anchor="middle", mono=True, fill=INK2)
        fx = xc - off
        svg.line(fx, in_y - 12, fx, fwd_y + chh, arrow=True, sw=1.3)
        svg.rect(fx - cw / 2, fwd_y, cw, chh, **gru)
        svg.text(fx, fwd_y + 23, "→", size=16, anchor="middle", weight=700)
        svg.line(fx, fwd_y, fx, out_y + chh, arrow=True, sw=1.3)
        if bidirectional:
            bxc = xc + off
            svg.line(bxc, in_y - 12, bxc, back_y + chh, arrow=True, sw=1.3)
            svg.rect(bxc - cw / 2, back_y, cw, chh, **gru)
            svg.text(bxc, back_y + 23, "←", size=16, anchor="middle", weight=700)
            svg.line(bxc, back_y, bxc, out_y + chh, arrow=True, sw=1.3)
        svg.rect(xc - 40, out_y, 80, chh, fill=fill_of("op"), stroke=HUES["op"], sw=1.3, rx=6)
        svg.text(xc, out_y + 23, str(width), size=13.5, anchor="middle", mono=True)
        if i + 1 < len(cols):  # the hidden state passed along time
            nxt, elided = cols[i + 1][0], cols[i + 1][1] is None
            svg.line(fx + cw / 2, fwd_y + chh / 2, (nxt - 14) if elided else (nxt - off - cw / 2 - 2), fwd_y + chh / 2,
                     arrow=True, sw=1.3, color=HUES["gru"])
            if bidirectional:
                svg.line((nxt - 12) if elided else (nxt + off - cw / 2), back_y + chh / 2, xc + off + cw / 2 + 2,
                         back_y + chh / 2, arrow=True, sw=1.3, color=HUES["gru"])
    return in_y + 12


def draw(ex):
    T, S, D, V = ex["frames"], ex["steps"], ex["dim"], ex["vocab"]
    Hd, L, par = ex["hidden"], ex["layers"], ex["params"]
    fps = (T - 1) / ex["times"][-1]
    svg = Svg(W, H)
    header(svg, "Model B: BiGRU CTC recognizer, and its streaming twin",
           f"Tensor shapes for one validation clip, “{ex['label']}”: {T} frames ({ex['times'][-1]:.1f} s at {fps:.0f} fps) "
           f"→ {S} output steps · {par['total']:,} parameters (streaming twin: {par['stream_total']:,})",
           [("linear", "Linear"), ("conv", "Convolution"), ("gru", "Recurrence (GRU)"), ("op", "Norm, mask, data op")],
           ["FORWARD PASS", "ZOOM: THE RECURRENT ENCODER", "ZOOM: EACH SUB-LAYER"])

    # ---- column A: the forward pass (front end identical to model A's)
    stages = [
        ("Hand landmarks", "MediaPipe, 21 × (x, y), in palm units", "op", None, f"[{T}, 21, 2]"),
        ("featurize", "vs. wrist 40 + wrist 2 + frame deltas 42", "op", None, f"[1, {T}, 84]"),
        ("normalize", "train-set mean / std, zero the padding", "op", None, f"[1, {T}, 84] + mask [1, {T}, 1]"),
        (f"Linear 84 → {D}", "input projection", "linear", par["proj"], f"[1, {T}, {D}]"),
        ("ConvBlock", "depthwise conv k = 11 + MLP, full frame rate", "conv", par["front"], f"[1, {T}, {D}]"),
        (f"Subsample × {ex['stride']}", f"x[:, ::{ex['stride']}]: {T} → ⌈{T} / {ex['stride']}⌉ = {S} steps", "op",
         None, f"[1, {S}, {D}]"),
        ("ConvBlock", "same block at half rate: ±10 frames", "conv", par["front"], f"[1, {S}, {D}]"),
        (f"Bidirectional GRU × {L}", f"forward + backward, {Hd} each → {2 * Hd}", "block", par["rnn"], f"[1, {S}, {2 * Hd}]"),
        (f"LayerNorm, Linear {2 * Hd} → {V}", f"+ log_softmax: CTC head, blank + {V - 1} characters", "linear",
         par["head"], f"[1, {S}, {V}] log-probs"),
    ]
    ys = forward_column(svg, stages, "GRUCTC.forward · PyTorch")

    # ---- column B: the recurrent encoder, both ways and streaming
    bx, by, bw, bhh = 620, 150, 530, 930
    svg.rect(bx, by, bw, bhh, fill=PLANE, stroke=RULE, sw=1.2, rx=12)
    svg.line(AX + AW, ys[7], bx, by, color=MUTED, sw=1.1, dash="5 4")
    svg.line(AX + AW, ys[7] + BH, bx, by + bhh, color=MUTED, sw=1.1, dash="5 4")
    svg.text(bx + 22, by + 38, "Bidirectional GRU", size=20, weight=700)
    svg.text(bx + bw - 22, by + 38, f"{par['rnn']:,} parameters", size=14, fill=MUTED, anchor="end")
    svg.text(bx + 22, by + 62, f"nn.GRU({D}, {Hd}, num_layers={L}, bidirectional=True)", size=13, fill=MUTED, mono=True)
    y = unrolled(svg, by + 86, S, True, 2 * Hd) + 30
    for s in ["h→ carries what was signed so far, h← what is still to come:",
              "every output step sees the whole clip, as attention does in A.",
              f"× {L} layers: layers 2 and 3 read the {2 * Hd} outputs of the layer below.",
              "Packed sequences: h← starts at the clip's own last step."]:
        svg.text(bx + 22, y, s, size=14, fill=INK2)
        y += 22

    sy = y + 14
    svg.rect(bx + 14, sy, bw - 28, by + bhh - 14 - sy, fill="#ffffff", stroke=RULE, sw=1.2, rx=10)
    svg.text(bx + 34, sy + 34, "Streaming twin", size=20, weight=700)
    svg.text(bx + bw - 34, sy + 34, f"{par['stream_total']:,} parameters", size=14, fill=MUTED, anchor="end")
    svg.text(bx + 34, sy + 58, f"bidirectional=False · GRU {ex['stream_hidden']} · causal ConvBlocks", size=13,
             fill=MUTED, mono=True)
    y = unrolled(svg, sy + 78, S, False, ex["stream_hidden"]) + 28
    for s in ["Forward only, and the front-end convs see only past frames:",
              f"output step s depends on frames 0 … {ex['stride']}s, so letters appear",
              "while you spell. This drives the app's live preview.",
              f"stream(chunk, state) continues from the last chunk; the pieces",
              "join into exactly the offline output (tests/test_bigru.py).",
              "Without future context it misses more letters: 1,099 vs 711",
              "on validation, against B trained the same way (no augmentation).",
              [("On this clip: “", {}), (ex["stream_decoded"], {"font_weight": 700, "fill": INK}),
               ("”. Test CER 7.47% vs 5.14%, same comparison.", {})]]:
        svg.text(bx + 34, y, s, size=14, fill=INK2)
        y += 22

    # ---- column C: inside each sub-layer
    subpanels(svg, [
        ("GRU cell", "gru", f"{par['rnn']:,} parameters in {2 * L} cells",
         [(["x(s), h(s−1)"], "op", 1.1), (["Linear", f"→ 3 × {Hd}"], "linear", 1),
          (["sigmoid", "gates r, z"], "act", 1), (["candidate n", "tanh(Wx + r ⊙ Uh)"], "gru", 1.55),
          (["new state h(s)", "(1 − z) ⊙ n + z ⊙ h(s−1)"], "gru", 1.85)],
         ["Gates decide, per feature, how much of the previous state to keep (z) and to reuse (r).",
          f"One cell per layer and direction, with the same weights at every step: {L} layers × 2.",
          f"{Hd} per direction ({ex['stream_hidden']} in the streaming twin) keeps both near model A's 3M parameters."],
         "torch.nn.GRU"),
        ("Packed sequences", "op", "no parameters",
         [(["padded batch", f"[B, T′, {D}]"], "op", 1.2), (["pack_padded", "_sequence"], "op", 1.25),
          ([f"{L}-layer GRU", "both directions"], "gru", 1.2), (["pad_packed", "_sequence"], "op", 1.25),
          ([f"LayerNorm {2 * Hd}", "× mask"], "op", 1.2)],
         ["Clips of different lengths share a batch; packed, each runs only over its own steps.",
          "So h← starts at the clip's last real step: a padded batch gives each clip's solo output.",
          "ONNX export (one clip, no padding) skips packing; the browser app runs it that way."],
         "torch.nn.utils.rnn"),
        ("CausalConvBlock", "conv", f"{par['stream_front']:,} parameters, streaming front end",
         [(["LayerNorm"], "op", 1), (["× mask"], "op", 0.8), (["prepend last", "10 steps"], "op", 1.1),
          (["depthwise", "conv k = 11"], "conv", 1.1), (["Linear", f"{D} → {2 * D}"], "linear", 1),
          (["GELU"], "act", 0.8), (["Linear", f"{2 * D} → {D}"], "linear", 1), (["+ x, × mask", "residual"], "op", 1.1)],
         ["The ConvBlock below, padded on the left only: step s never looks at step s + 1.",
          "In stream(), the 10 steps come from the previous chunk, so chunks join seamlessly."]),
        ("ConvBlock", "conv", f"{par['front']:,} parameters, front end",
         [(["LayerNorm"], "op", 1), (["× mask"], "op", 0.8), (["depthwise", "conv k = 11"], "conv", 1.1),
          (["Linear", f"{D} → {2 * D}"], "linear", 1), (["GELU"], "act", 0.8),
          (["Linear", f"{2 * D} → {D}"], "linear", 1), (["+ x, × mask", "residual"], "op", 1.1)],
         ["Model A's front end, unchanged: the same block at full and at half frame rate.",
          "So A and B differ only in the encoder: attention + convolution vs recurrence."]),
    ])
    decoded = output_panel(svg, ex, temperature=TEMPERATURE)
    return svg.render(), decoded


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
    print(f"{args.label!r} decoded as {decoded!r} (streaming twin: {example['stream_decoded']!r}): "
          f"wrote {args.out}.svg" + (" and .png" if png else ""))


if __name__ == "__main__":
    main()
