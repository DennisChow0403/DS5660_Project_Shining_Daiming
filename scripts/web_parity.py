#!/usr/bin/env python3
"""Check the static site's JavaScript pipeline (web/engine.js) against the server.

    cd tests/web && npm install && cd ../..          # once: onnxruntime-node
    python scripts/web_parity.py                      # 200 validation clips, about 2 minutes
    python scripts/web_parity.py --clips 0 --synthetic 12   # no dataset needed (used by the tests)

Each validation clip becomes browser frames, as the web app would send them: its hand
landmarks drawn into a 1280x720 video at a random size and place, mirrored for some
clips, timestamps at 24 or 30 fps with jitter, and some frames without a hand. Every
attempt (the clip's label and a synthetic mistake) is scored by the server
(FastAPI TestClient, PyTorch) and by web/engine.js in Node (ONNX Runtime, the
exported models), and the two results are compared field by field. Recorded-sample
scoring, the live preview and the input checks are compared too.
Exits with status 1 if any field differs beyond the float tolerances below.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient  # noqa: E402

from fingercoach.data import fsboard  # noqa: E402
from fingercoach.export import export_onnx  # noqa: E402
from fingercoach.models import load_model  # noqa: E402
from fingercoach.scoring import LogisticCalibrator, Scorer  # noqa: E402
from fingercoach.scoring.negatives import KINDS, perturb  # noqa: E402
from server.app import TARGET, create_app  # noqa: E402

RUNS = os.path.join(ROOT, "runs", "kaggle")
NODE_DIR = os.path.join(ROOT, "tests", "web")
EXACT = ("ok", "reason", "target", "decoded", "num_steps", "frames", "hand_frames", "mirrored", "sample", "signed",
         "text")
LETTER_EXACT = ("char", "status", "looks_like", "steps")


def browser_frames(landmarks, times, rng, fps=None):
    """Stage-1 landmarks (palm units, 30 fps) -> frames as the web app sends them (pixels in a 1280x720 video)."""
    fps = fps or float(rng.choice([24.0, 30.0]))
    grid = np.arange(times[0], times[-1] + 1e-9, 1 / fps)
    src = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
    scale, cx, cy = rng.uniform(50, 140), rng.uniform(300, 980), rng.uniform(220, 500)
    flip = rng.random() < 0.3  # a left hand / unmirrored camera
    pixels = landmarks[src] * scale + [cx, cy]
    if flip:
        pixels[..., 0] = 1280 - pixels[..., 0]
    with_z = rng.random() < 0.5
    lead, tail = rng.integers(0, 8, size=2)
    frames = [dict(t=None, landmarks=None, handedness=None) for _ in range(lead)]
    for p in pixels:
        hand = None if rng.random() < 0.05 else p
        label = ("Left" if flip else "Right") if rng.random() > 0.1 else ("Right" if flip else "Left")
        points = None if hand is None else [[float(x), float(y)] + ([float(rng.normal())] if with_z else [])
                                            for x, y in hand]
        frames.append(dict(t=None, landmarks=points, handedness=label if points else None))
    frames += [dict(t=None, landmarks=None, handedness=None) for _ in range(tail)]
    start = rng.uniform(0, 3)
    for i, f in enumerate(frames):
        f["t"] = float(start + i / fps + rng.normal(0, 0.003))
    frames.sort(key=lambda f: f["t"])
    return frames


def synthetic_clip(rng, n=None):
    """A hand-like stage-1 clip (palm units) without the dataset: a fixed shape with moving fingers."""
    n = n or int(rng.integers(40, 160))
    base = np.zeros((21, 2))
    for finger, (dx, start) in enumerate([(-0.9, 1), (-0.4, 5), (0.0, 9), (0.35, 13), (0.7, 17)]):
        for k in range(4):
            base[start + k] = [dx * (1 + 0.15 * k), -0.4 - 0.75 * (k + (finger > 0))]
    phase = rng.uniform(0, 2 * np.pi, size=(21, 1))
    t = np.arange(n) / 30
    motion = 0.25 * np.sin(2 * np.pi * rng.uniform(0.5, 2) * t[:, None, None] + phase[None])
    clip = base[None] + motion + rng.normal(0, 0.02, size=(n, 21, 2))
    clip[:, 0] = rng.normal(0, 0.02, size=(n, 2))
    return dict(landmarks=clip.astype(np.float32), times=t.astype(np.float32), label=str(rng.choice(
        ["hello", "cat", "book", "maria", "james", "pizza", "kevin", "letter", "new york"])))


def build_cases(clips, rng, preview):
    cases = []
    for i, c in enumerate(clips):
        targets = [c["label"]] + [a.target for k in rng.permutation(KINDS)[:2] if (a := perturb(c["label"], k, rng))]
        frames = browser_frames(c["landmarks"], c["times"], rng)
        for target in targets:
            cases.append(dict(kind="frames", target=target, frames=frames))
            cases.append(dict(kind="sample", sample=i, target=target))
        if preview and i % 4 == 0:
            for share in (0.3, 0.7, 1.0):
                cases.append(dict(kind="preview", frames=frames[:max(1, int(share * len(frames)))]))
    # input checks and the quality gate
    frames = browser_frames(clips[0]["landmarks"], clips[0]["times"], rng, fps=30.0)
    cases += [
        dict(kind="frames", target="cat", frames=[dict(t=i / 30, landmarks=None) for i in range(30)]),
        dict(kind="frames", target="cat", frames=[dict(f, landmarks=f["landmarks"] if i % 3 == 0 else None)
                                                  for i, f in enumerate(frames)]),
        dict(kind="frames", target="alphabet soup", frames=frames[:9]),
        dict(kind="frames", target="ab", frames=frames[:1]),
        dict(kind="frames", target="  Hello   World ", frames=frames),
        dict(kind="frames", target="c4t", frames=frames),
        dict(kind="frames", target="", frames=frames),
        dict(kind="frames", target="a" * 31, frames=frames),
        dict(kind="frames", target="cat", frames=[dict(t=0, landmarks=[[1, 2]] * 5)]),
        dict(kind="frames", target="cat", frames=[dict(f, t=round(f["t"], 1)) for f in frames]),  # repeated stamps
    ]
    return cases


def server_results(client, cases):
    out = []
    for c in cases:
        if c["kind"] == "frames":
            r = client.post("/api/score", json=dict(target=c["target"], frames=c["frames"]))
        elif c["kind"] == "sample":
            r = client.post(f"/api/samples/{c['sample']}/score", json=dict(target=c["target"]))
        else:
            r = client.post("/api/preview", json=dict(frames=c["frames"]))
        out.append(r.json() if r.status_code == 200 else dict(error=r.status_code))
    return out


def close(a, b, rel, abs_):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= abs_ + rel * abs(a)


def compare(py, js):
    """List of (field, python value, javascript value) that differ."""
    if "error" in py or "error" in js:
        return [] if ("error" in py) == ("error" in js) else [("error", py.get("error"), js.get("error"))]
    diffs = [(k, py.get(k), js.get(k)) for k in EXACT if k in py and py.get(k) != js.get(k)]
    for key, rel, abs_ in (("score", 0, 0.15), ("fps", 0, 0.051), ("log_likelihood", 1e-4, 1e-3)):
        if key in py and not close(py[key], js.get(key), rel, abs_):
            diffs.append((key, py[key], js.get(key)))
    for key in (py.get("features") or {}):
        if not close(py["features"][key], (js.get("features") or {}).get(key), 1e-3, 1e-3):
            diffs.append((f"features.{key}", py["features"][key], js["features"].get(key)))
    for i, (a, b) in enumerate(zip(py.get("letters", []), js.get("letters", []))):
        for k in LETTER_EXACT:
            if a.get(k) != b.get(k):
                diffs.append((f"letters[{i}].{k}", a.get(k), b.get(k)))
        for k, rel, abs_ in (("conf", 0, 1e-3), ("sub_margin", 1e-3, 1e-3), ("del_margin", 1e-3, 1e-3),
                             ("t_start", 0, 1e-5), ("t_end", 0, 1e-5)):
            if not close(a.get(k), b.get(k), rel, abs_):
                diffs.append((f"letters[{i}].{k}", a.get(k), b.get(k)))
    if len(py.get("letters", [])) != len(js.get("letters", [])):
        diffs.append(("letters", len(py["letters"]), len(js.get("letters", []))))
    if "replay" in py:
        a, b = py["replay"], js.get("replay") or {}
        same = (np.shape(a["landmarks"]) == np.shape(b.get("landmarks"))
                and np.allclose(a["landmarks"], b["landmarks"], atol=1.5e-3)
                and np.allclose(a["times"], b["times"], atol=1.5e-4))
        if not same:
            diffs.append(("replay", np.shape(a["landmarks"]), np.shape(b.get("landmarks"))))
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(RUNS, "conformer-30ep"))
    ap.add_argument("--preview-run", default=os.path.join(RUNS, "bigru-stream-30ep-lr1e-3"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "processed"))
    ap.add_argument("--clips", type=int, default=200, help="validation clips (letters-only phrases)")
    ap.add_argument("--synthetic", type=int, default=0, help="synthetic clips, for a run without the dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", help="folder to keep the cases and both results in")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    model, tokens, _ = load_model(os.path.join(args.run, "run", "best.pt"))
    calibration = os.path.join(args.run, "scoring", "calibration.json")
    scorer = Scorer(model, tokens, LogisticCalibrator.load(calibration))
    preview = None
    if args.preview_run:
        preview_model, preview_tokens, _ = load_model(os.path.join(args.preview_run, "run", "best.pt"))
        preview = Scorer(preview_model, preview_tokens)

    clips = []
    path = os.path.join(args.data, "validation.npz")
    if args.clips and os.path.exists(path):
        split = fsboard.ProcessedSplit(path)
        labels, sensitive = split.data["labels"], split.data["sensitive"]
        pool = [i for i in range(len(split)) if TARGET.fullmatch(str(labels[i])) and not sensitive[i]]
        clips += [split[int(i)] for i in sorted(rng.choice(pool, min(args.clips, len(pool)), replace=False))]
    elif args.clips:
        print(f"no {path}: synthetic clips only")
    clips += [synthetic_clip(rng) for _ in range(args.synthetic)]
    if not clips:
        sys.exit("no clips: pass --synthetic N without the dataset")
    samples = [dict(label=c["label"], landmarks=c["landmarks"], times=c["times"] - c["times"][0]) for c in clips]
    cases = build_cases(clips, rng, preview is not None)

    work = args.keep or tempfile.mkdtemp(prefix="web-parity-")
    os.makedirs(work, exist_ok=True)
    spec = dict(
        model=dict(onnx=os.path.join(work, "model.onnx"), tokens=tokens, stride=scorer.stride),
        preview=dict(onnx=os.path.join(work, "preview.onnx"), tokens=preview.tokens, stride=preview.stride)
        if preview else None,
        calibration=scorer.calibrator.to_dict(),
        samples=[dict(label=s["label"], landmarks=s["landmarks"].tolist(), times=s["times"].tolist()) for s in samples],
        cases=cases)
    export_onnx(model, spec["model"]["onnx"])
    if preview:
        export_onnx(preview.model, spec["preview"]["onnx"])
    with open(os.path.join(work, "cases.json"), "w") as f:
        json.dump(spec, f)

    print(f"{len(clips)} clips, {len(cases)} cases; server...", flush=True)
    client = TestClient(create_app(scorer, samples, dict(model="parity"), preview=preview))
    expected = server_results(client, cases)
    print("web/engine.js in Node...", flush=True)
    subprocess.run(["node", os.path.join(NODE_DIR, "run_engine.mjs"), os.path.join(work, "cases.json"),
                    os.path.join(work, "engine.json")], check=True)
    with open(os.path.join(work, "engine.json")) as f:
        got = json.load(f)
    with open(os.path.join(work, "server.json"), "w") as f:
        json.dump(expected, f)

    failures = [(i, compare(a, b)) for i, (a, b) in enumerate(zip(expected, got))]
    failures = [(i, d) for i, d in failures if d]
    kinds = {k: sum(c["kind"] == k for c in cases) for k in ("frames", "sample", "preview")}
    letters = sum(len(r.get("letters", [])) for r in expected)
    print(f"compared {len(cases)} results ({kinds}; {letters} letters, "
          f"{sum('error' in r for r in expected)} rejected inputs): {len(failures)} differ")
    for i, diffs in failures[:20]:
        print(f"  case {i} ({cases[i]['kind']}, {cases[i].get('target')!r}): {diffs[:4]}")
    if args.keep:
        print(f"cases and results in {work}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
