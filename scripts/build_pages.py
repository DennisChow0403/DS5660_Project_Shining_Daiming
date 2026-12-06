#!/usr/bin/env python3
"""Build FingerCoach as a static site that runs entirely in the browser (GitHub Pages or any static host).

    python scripts/build_pages.py                                   # into build/pages/
    python -m http.server -d build/pages 8001                       # try it: http://localhost:8001
    python scripts/build_pages.py --out ~/Personal_website/DennisChow0403.github.io/fingercoach

There is no server. The page runs MediaPipe HandLandmarker, the preprocessing, the
recognizer (ONNX Runtime Web, in a worker) and the scorer in the browser: web/engine.js
is the JavaScript port of the server's pipeline, and scripts/web_parity.py checks that it
gives the server's results. The local server (python -m server.app) stays the backup.

Layout of the output:

    index.html            web/index.html, marked to score in the browser
    static/               web/app.js, engine.js, infer-worker.js, style.css
    model/config.json     tokens, stride, calibration and model info
    model/model.onnx      the scoring model (default: model A)
    model/preview.onnx    the live-preview model (default: model B's streaming variant)
    model/samples.json    recorded validation samples, only with --samples

--samples ships 24 validation clips (hand landmarks only, about 1 MB) for the "Recorded
samples" tab. They derive from OpenFS (non-commercial research use) and FSboard: decide
as a team before publishing them. Without --samples the tab is hidden.
"""
import argparse
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fingercoach.export import check_onnx, export_onnx, onnx_session  # noqa: E402
from fingercoach.models import load_model  # noqa: E402
from fingercoach.scoring import LogisticCalibrator, Scorer  # noqa: E402

RUNS = os.path.join(ROOT, "runs", "kaggle")
WEB_FILES = ("app.js", "engine.js", "infer-worker.js", "style.css")


def export(run, path):
    """ONNX file for run/best.pt, checked against PyTorch. Returns (model, tokens, config, epoch)."""
    checkpoint = os.path.join(run, "run", "best.pt")
    model, tokens, config = load_model(checkpoint)
    size = export_onnx(model, path)
    diff = check_onnx(model, onnx_session(path), frame_counts=(1, 37, 180, 600))
    if diff > 1e-4:
        sys.exit(f"{path}: ONNX differs from PyTorch by {diff:.1e}")
    print(f"{config['model']}: {path} ({size / 1e6:.1f} MB, max |ONNX - PyTorch| = {diff:.1e})")
    epoch = torch.load(checkpoint, map_location="cpu", weights_only=False).get("epoch")
    return model, tokens, config, epoch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(RUNS, "conformer-30ep"),
                    help="run folder with run/best.pt and scoring/calibration.json")
    ap.add_argument("--preview-run", default=os.path.join(RUNS, "bigru-stream-30ep-lr1e-3"),
                    help='live-preview model ("" for none)')
    ap.add_argument("--samples", action="store_true", help="ship the recorded validation samples (see above)")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "processed"), help="for --samples")
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "pages"))
    args = ap.parse_args()

    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.isdir(out) and os.listdir(out) and not os.path.exists(os.path.join(out, "model", "config.json")):
        sys.exit(f"{out} is not empty and is not an earlier build: refusing to replace it")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "static"))
    os.makedirs(os.path.join(out, "model"))
    with open(os.path.join(ROOT, "web", "index.html")) as f:
        html = f.read()
    marker = '<meta charset="utf-8">'
    assert html.count(marker) == 1, "web/index.html: expected one charset meta tag"
    with open(os.path.join(out, "index.html"), "w") as f:  # tells app.js to score in the browser
        f.write(html.replace(marker, marker + '\n  <meta name="fingercoach-backend" content="browser">'))
    for name in WEB_FILES:
        shutil.copy2(os.path.join(ROOT, "web", name), os.path.join(out, "static", name))

    model, tokens, config, epoch = export(args.run, os.path.join(out, "model", "model.onnx"))
    calibration_path = os.path.join(args.run, "scoring", "calibration.json")
    calibrator = LogisticCalibrator.load(calibration_path) if os.path.exists(calibration_path) else None
    if calibrator is None:
        print(f"no {calibration_path}: letters are scored, the word score is not")
    site = dict(
        info=dict(model=config["model"], params=config.get("params"), epochs=epoch,
                  flag_below=calibrator.info.get("flag_below") if calibrator else None),
        model=dict(file="model.onnx", tokens=tokens, stride=getattr(model, "ctc_stride", 1)),
        calibration=calibrator.to_dict() if calibrator else None, preview=None, samples=None)
    if args.preview_run:
        preview, preview_tokens, preview_config, _ = export(args.preview_run, os.path.join(out, "model", "preview.onnx"))
        site["preview"] = dict(file="preview.onnx", tokens=preview_tokens, stride=getattr(preview, "ctc_stride", 1))
        site["info"]["preview_model"] = preview_config["model"]
    if args.samples:
        from server.app import load_samples
        samples = load_samples(Scorer(model, tokens), args.data)
        if not samples:
            sys.exit(f"--samples needs {args.data}/validation.npz")
        with open(os.path.join(out, "model", "samples.json"), "w") as f:
            json.dump([dict(label=s["label"], landmarks=s["landmarks"].round(4).tolist(),
                            times=s["times"].round(4).tolist()) for s in samples], f, separators=(",", ":"))
        site["samples"] = "samples.json"
        print(f"included {len(samples)} recorded samples")
    with open(os.path.join(out, "model", "config.json"), "w") as f:
        json.dump(site, f, indent=1)

    size = sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(out) for n in names)
    print(f"built {out} ({size / 1e6:.1f} MB). Try it: python -m http.server -d '{out}' 8001")


if __name__ == "__main__":
    main()
