"""FingerCoach practice server: scores fingerspelling attempts from browser hand landmarks.

    python -m server.app            # then open http://localhost:8000

The browser runs MediaPipe HandLandmarker and sends hand landmarks only, never
video. The server runs the same preprocessing as training, the CTC recognizer
and the practice-mode scorer. If data/processed/validation.npz is present,
a few validation clips are offered as recorded samples (or from a small file
written by --export-samples, for a deployment without the dataset). With
--record-dir, every webcam attempt (target, landmarks, result) is saved for the
webcam sanity check. With --preview-checkpoint (model B's streaming variant),
the page shows what the model reads while the learner is still spelling.
See server/README.md for the API.
"""
import argparse
import json
import os
import re
import time
import uuid

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fingercoach.ctc import greedy_decode
from fingercoach.data import fsboard, preprocess
from fingercoach.models import load_model
from fingercoach.scoring import LogisticCalibrator, Scorer, check_quality

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
RUN = os.path.join(ROOT, "runs", "kaggle", "conformer-30ep")  # model A, 30 epochs
TARGET = re.compile(r"[a-z]+( [a-z]+)*")
MAX_TARGET = 30
MAX_FRAMES = 60 * 60  # one minute at 60 fps


class Frame(BaseModel):
    t: float  # seconds since the recording started
    landmarks: list[list[float]] | None = None  # 21 [x, y(, z)] in video pixels, or null without a hand
    handedness: str | None = None  # MediaPipe's "Left" / "Right"


class ScoreRequest(BaseModel):
    target: str
    frames: list[Frame] = Field(max_length=MAX_FRAMES)


class SampleScoreRequest(BaseModel):
    target: str


class PreviewRequest(BaseModel):
    frames: list[Frame] = Field(max_length=MAX_FRAMES)


def clean_target(text):
    target = " ".join(text.lower().split())
    if not TARGET.fullmatch(target) or len(target) > MAX_TARGET:
        raise HTTPException(400, f"Use letters a-z and single spaces, at most {MAX_TARGET} characters.")
    return target


def frames_to_hands(frames):
    """Browser frames -> (hands for `preprocess.normalize_clip`, label, fps, frames with a hand).

    Timestamps become frame indices at the recording's average frame rate, so
    frames without a hand become gaps, as in the training data.
    """
    t = np.array([f.t for f in frames], np.float64)
    span = t[-1] - t[0] if len(t) else 0.0
    fps = (len(t) - 1) / span if len(t) > 1 and span > 0 else preprocess.TARGET_FPS
    index = np.round((t - t[0]) * fps).astype(np.int64) if len(t) else np.zeros(0, np.int64)
    seen = [i for i, f in enumerate(frames) if f.landmarks is not None]
    if not seen:
        return None, None, fps, 0
    poses = np.array([frames[i].landmarks for i in seen], np.float64)
    if poses.ndim != 3 or poses.shape[1] != preprocess.NUM_LANDMARKS or poses.shape[2] < 2:
        raise HTTPException(400, "Each frame needs 21 landmarks with at least x and y.")
    index = index[seen]
    keep = np.r_[True, np.diff(index) > 0]  # one detection per frame index
    left = sum(frames[i].handedness == "Left" for i in seen)
    label = "left" if left > len(seen) / 2 else "right"
    hands = {"right": None, "left": None}
    hands[label] = (poses[keep, :, :2], index[keep])
    return hands, label, fps, len(seen)


def replay(landmarks, times):
    """Stage-1 landmarks (palm units) and times for drawing the skeleton in the browser."""
    return dict(landmarks=np.round(np.asarray(landmarks, np.float64), 3).tolist(),
                times=np.round(np.asarray(times, np.float64), 4).tolist())


def load_samples(scorer, data_dir, count=24, misread=6, seed=0):
    """Recorded validation clips of short names and places, mostly ones the model reads correctly."""
    path = os.path.join(data_dir, "validation.npz")
    if not os.path.exists(path):
        return []
    split = fsboard.ProcessedSplit(path)
    labels, sensitive = split.data["labels"], split.data["sensitive"]
    pool = [i for i in range(len(split))
            if TARGET.fullmatch(str(labels[i])) and 5 <= len(str(labels[i])) <= 16 and not sensitive[i]]
    pool = np.random.default_rng(seed).permutation(pool)[:400]
    clips = [split[int(i)] for i in pool]
    log_probs = scorer.log_probs([c["landmarks"] for c in clips])
    right, wrong = [], []
    for clip, lp in zip(clips, log_probs):
        decoded = greedy_decode(lp[None], np.array([len(lp)]), scorer.tokens)[0]
        (right if decoded == clip["label"] else wrong).append(clip)
    picked = right[:count - misread] + wrong[:misread]
    picked.sort(key=lambda c: c["label"])
    return [dict(label=c["label"], landmarks=c["landmarks"], times=c["times"] - c["times"][0]) for c in picked]


def save_samples(samples, path):
    """Write recorded samples to a small npz (landmarks float16), for a deployment without the dataset."""
    lengths = [len(s["times"]) for s in samples]
    np.savez_compressed(path, labels=np.array([s["label"] for s in samples]),
                        offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
                        landmarks=np.concatenate([s["landmarks"] for s in samples]).astype(np.float16),
                        times=np.concatenate([s["times"] for s in samples]).astype(np.float32))


def read_samples(path):
    with np.load(path) as f:
        o = f["offsets"]
        return [dict(label=str(f["labels"][i]), landmarks=f["landmarks"][o[i]:o[i + 1]].astype(np.float32),
                     times=f["times"][o[i]:o[i + 1]]) for i in range(len(o) - 1)]


def create_app(scorer, samples=(), info=None, record_dir=None, preview=None):
    """preview: a Scorer whose model reads the frames so far during recording (POST /api/preview)."""
    app = FastAPI(title="FingerCoach")
    samples = list(samples)
    info = dict(info or {}, samples=len(samples), stride=scorer.stride, preview=preview is not None)
    if record_dir:
        os.makedirs(record_dir, exist_ok=True)

    def record(req, result):
        """Save one webcam attempt: landmarks only, for the webcam sanity check (python scripts/webcam_check.py)."""
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{result['target'].replace(' ', '_')}-{uuid.uuid4().hex[:6]}"
        keep = ("ok", "reason", "target", "score", "decoded", "features", "frames", "hand_frames", "fps", "mirrored")
        with open(os.path.join(record_dir, name + ".json"), "w") as f:
            json.dump(dict(target=result["target"], frames=[fr.model_dump() for fr in req.frames],
                           result={k: result.get(k) for k in keep},
                           letters=[{k: x.get(k) for k in ("char", "conf", "status", "looks_like")}
                                    for x in result.get("letters", [])]), f)

    def run(landmarks, times, target, extra):
        start = time.perf_counter()
        result = scorer(landmarks, times, target)
        return dict(result, replay=replay(landmarks, times), latency_ms=round(1000 * (time.perf_counter() - start), 1),
                    **extra)

    @app.get("/api/info")
    def get_info():
        return info

    @app.post("/api/score")
    def score_attempt(req: ScoreRequest):
        target = clean_target(req.target)
        hands, label, fps, num_hand = frames_to_hands(req.frames)
        extra = dict(frames=len(req.frames), hand_frames=num_hand, fps=round(fps, 1))
        reason = check_quality(len(req.frames), num_hand, target, scorer.stride)
        clip = None if reason else preprocess.normalize_clip(hands, fps=fps, hand=label)
        if clip is None:
            result = dict(ok=False, reason=reason or "no_hand", target=target, score=None, letters=[], **extra)
        else:
            result = run(clip.landmarks, clip.times, target, dict(extra, mirrored=clip.mirrored))
        if record_dir:
            record(req, result)
        return result

    @app.post("/api/preview")
    def preview_attempt(req: PreviewRequest):
        """Greedy transcript of the frames so far: the live preview while recording."""
        if preview is None:
            raise HTTPException(404, "No preview model: start the server with --preview-checkpoint.")
        hands, label, fps, num_hand = frames_to_hands(req.frames)
        clip = preprocess.normalize_clip(hands, fps=fps, hand=label) if num_hand else None
        if clip is None:
            return dict(text="", hand_frames=num_hand)
        log_probs = preview.log_probs([clip.landmarks])[0]
        return dict(text=greedy_decode(log_probs[None], np.array([len(log_probs)]), preview.tokens)[0],
                    hand_frames=num_hand)

    @app.get("/api/samples")
    def list_samples():
        return [dict(id=i, label=s["label"]) for i, s in enumerate(samples)]

    def sample(i):
        if not 0 <= i < len(samples):
            raise HTTPException(404, "No such sample.")
        return samples[i]

    @app.get("/api/samples/{i}")
    def get_sample(i: int):
        s = sample(i)
        return dict(id=i, label=s["label"], replay=replay(s["landmarks"], s["times"]))

    @app.post("/api/samples/{i}/score")
    def score_sample(i: int, req: SampleScoreRequest):
        s = sample(i)
        return run(s["landmarks"], s["times"], clean_target(req.target), dict(sample=i, signed=s["label"]))

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", default=os.path.join(RUN, "run", "best.pt"))
    ap.add_argument("--calibration", default=os.path.join(RUN, "scoring", "calibration.json"),
                    help="from python -m fingercoach.scoring.evaluate")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "processed"), help="for the recorded samples")
    ap.add_argument("--samples", help="recorded samples from --export-samples instead of the validation split")
    ap.add_argument("--export-samples", metavar="PATH", help="write the recorded samples to PATH and exit")
    ap.add_argument("--record-dir", help="save every webcam attempt (landmarks, result) here as JSON")
    ap.add_argument("--preview-checkpoint", help="model for the live preview while recording "
                    "(model B's streaming variant, e.g. runs/kaggle/bigru-stream-30ep-lr1e-3/run/best.pt)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()

    import uvicorn
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model, tokens, config = load_model(args.checkpoint)
    calibrator = LogisticCalibrator.load(args.calibration) if os.path.exists(args.calibration) else None
    if calibrator is None:
        print(f"No calibration at {args.calibration}: letters are scored, the word score is not.")
    scorer = Scorer(model, tokens, calibrator)
    epoch = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("epoch")
    info = dict(model=config["model"], params=config.get("params"), epochs=epoch,
                flag_below=calibrator.info.get("flag_below") if calibrator else None)
    if args.samples:
        samples = read_samples(args.samples) if os.path.exists(args.samples) else []
    else:
        samples = load_samples(scorer, args.data)
    if args.export_samples:
        save_samples(samples, args.export_samples)
        print(f"wrote {len(samples)} samples to {args.export_samples}")
        return
    print(f"Model {config['model']} ({config.get('params')} parameters), {len(samples)} recorded samples. "
          f"Open http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}"
          + (f". Recording attempts to {args.record_dir}" if args.record_dir else ""))
    preview = None
    if args.preview_checkpoint:
        preview_model, preview_tokens, preview_config = load_model(args.preview_checkpoint)
        preview = Scorer(preview_model, preview_tokens)
        info["preview_model"] = preview_config["model"]
    uvicorn.run(create_app(scorer, samples, info, args.record_dir, preview), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
