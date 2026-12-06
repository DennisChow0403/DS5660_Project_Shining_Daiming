#!/usr/bin/env python3
"""Train/deploy mismatch: MediaPipe HandLandmarker (the web app's tracker) vs the training landmarks.

The training landmarks come from MediaPipe Holistic run by OpenFS on the full
FSboard videos. The web app runs HandLandmarker (Tasks API, one hand) on a
webcam. This script re-extracts FSboard clips the way the app does and compares.

    # 1. extract: download each clip's video, track the hand, preprocess exactly as POST /api/score does
    python scripts/handlandmarker_check.py extract --clips 300 --out data/handlandmarker
    # 2. compare landmarks, and (with --run) recognition and scoring on both versions of the same clips
    python scripts/handlandmarker_check.py compare --hl data/handlandmarker/validation.npz \
        --run A=runs/kaggle/conformer-30ep --out results/handlandmarker-val.json

Clips: validation phrases of letters and spaces (names and places), not
sensitive, spread evenly over the signers. Videos come from the public FSboard
dataset (kagglehub, no login) and are deleted after tracking unless
--keep-videos: FSboard faces are not blurred, and only hand landmarks are kept.
Frames are downscaled so the long side is at most --max-side pixels (default
1280, a 720p webcam) before tracking; landmarks are stored in pixels of the
original frame. Per-clip results are cached, so an interrupted run resumes.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fingercoach.data import fsboard, preprocess  # noqa: E402

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
             "hand_landmarker.task")  # the model web/app.js loads
PHRASE = r"[a-z ]*[a-z][a-z ]*"


def pick_clips(split, count, seed):
    """Up to `count` letters-only, non-sensitive clips, spread evenly over the signers."""
    import re
    labels, signers, sensitive = (split.data[k] for k in ("labels", "signers", "sensitive"))
    rng = np.random.default_rng(seed)
    by_signer = {}
    for i in rng.permutation(len(split)):
        if re.fullmatch(PHRASE, str(labels[i])) and not sensitive[i]:
            by_signer.setdefault(str(signers[i]), []).append(int(i))
    picked, round_ = [], 0
    while len(picked) < count and any(round_ < len(v) for v in by_signer.values()):
        picked += [v[round_] for v in by_signer.values() if round_ < len(v)]
        round_ += 1
    return sorted(picked[:count])


def track_video(path, landmarker_factory, max_side):
    """Per decoded frame: (21 x [x, y] in original pixels or None, handedness or None). Returns (frames, fps, size)."""
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(path)
    # Pixel videos are often stored landscape with a rotation tag; OpenFS tracked the upright (portrait) frames.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and np.isfinite(fps) and 5 < fps < 121 else 30.0
    frames, size = [], None
    with landmarker_factory() as landmarker:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            h, w = bgr.shape[:2]
            size = (w, h)
            scale = min(1.0, max_side / max(w, h)) if max_side else 1.0
            if scale < 1:
                bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(image, int(round(i * 1000 / fps)))
            if res.hand_landmarks:
                pts = [[p.x * w, p.y * h] for p in res.hand_landmarks[0]]  # normalized -> original pixels
                frames.append((pts, res.handedness[0][0].category_name if res.handedness else None))
            else:
                frames.append((None, None))
            i += 1
    cap.release()
    return frames, fps, size


def extract(args):
    import kagglehub
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    from server.app import Frame, frames_to_hands

    split = fsboard.ProcessedSplit(os.path.join(args.data, f"{args.split}.npz"))
    picked = pick_clips(split, args.clips, args.seed)
    model_path = os.path.join(args.out, "hand_landmarker.task")
    cache = os.path.join(args.out, "cache", args.split)
    os.makedirs(cache, exist_ok=True)
    if not os.path.exists(model_path):
        urllib.request.urlretrieve(MODEL_URL, model_path)

    def factory():
        options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path),
                                               running_mode=vision.RunningMode.VIDEO, num_hands=args.num_hands)
        return vision.HandLandmarker.create_from_options(options)

    start = time.time()
    for n, i in enumerate(picked):
        name = str(split.data["clips"][i])
        out = os.path.join(cache, f"{name}.json")
        if os.path.exists(out):
            continue
        video = kagglehub.dataset_download("googleai/fsboard", path=f"daun_v3/video_clips/daun_v3-{args.split}/{name}.mp4")
        frames, fps, size = track_video(video, factory, args.max_side)
        if not args.keep_videos:
            os.remove(video)
        with open(out, "w") as f:
            json.dump(dict(clip=name, fps=fps, size=size, frames=frames), f)
        seen = sum(p is not None for p, _ in frames)
        print(f"[{n + 1}/{len(picked)}] {name}: {seen}/{len(frames)} frames with a hand, {fps:.1f} fps "
              f"({time.time() - start:.0f} s)", flush=True)

    clips, info, dropped = [], {k: [] for k in ("labels", "clips", "signers", "collections", "sensitive",
                                                 "video_frames", "hand_frames", "fps")}, []
    for i in picked:
        name = str(split.data["clips"][i])
        with open(os.path.join(cache, f"{name}.json")) as f:
            rec = json.load(f)
        # exactly what POST /api/score does with browser frames
        frames = [Frame(t=k / rec["fps"], landmarks=p, handedness=h) for k, (p, h) in enumerate(rec["frames"])]
        hands, label, fps, num_hand = frames_to_hands(frames)
        clip = preprocess.normalize_clip(hands, fps=fps, hand=label) if hands else None
        if clip is None:
            dropped.append(name)
            continue
        clips.append(clip)
        for key, value in (("labels", str(split.data["labels"][i])), ("clips", name),
                           ("signers", str(split.data["signers"][i])),
                           ("collections", str(split.data["collections"][i])), ("sensitive", False),
                           ("video_frames", len(frames)), ("hand_frames", num_hand), ("fps", rec["fps"])):
            info[key].append(value)
    path = os.path.join(args.out, f"{args.split}.npz")
    fsboard.save_split(path, clips, info)
    print(f"wrote {path}: {len(clips)} clips; no usable hand in {len(dropped)}: {dropped[:10]}")


def landmark_agreement(hl, ref):
    """Per clip: shape error (landmarks relative to the wrist, palm units) on frames both trackers saw."""
    common = np.intersect1d(hl["source_frames"], ref["source_frames"])
    if len(common) == 0:
        return None
    a = hl["landmarks"][np.searchsorted(hl["source_frames"], common)]
    b = ref["landmarks"][np.searchsorted(ref["source_frames"], common)]
    shape = np.linalg.norm((a - a[:, :1]) - (b - b[:, :1]), axis=-1)[:, 1:]  # [frames, 20]
    return dict(frames=len(common), shape_error=float(shape.mean()), shape_error_tips=float(shape[:, [3, 7, 11, 15, 19]].mean()))


def compare(args):
    from fingercoach.robustness import evaluate_condition, parse_run
    from fingercoach.models import load_model
    from fingercoach.scoring import LogisticCalibrator, Scorer

    hl = fsboard.ProcessedSplit(args.hl)
    ref = fsboard.ProcessedSplit(os.path.join(args.data, f"{args.split}.npz"))
    ref_index = {str(c): i for i, c in enumerate(ref.data["clips"])}
    pairs = [(i, ref_index[str(c)]) for i, c in enumerate(hl.data["clips"]) if str(c) in ref_index]
    per_clip = []
    for i, j in pairs:
        a, b = hl[i], ref[j]
        agree = landmark_agreement(a, b)
        per_clip.append(dict(clip=a["clip"], signer=a["signer"], label=a["label"],
                             video_frames=int(hl.data["video_frames"][i]), hl_hand_frames=int(hl.data["hand_frames"][i]),
                             holistic_frames=len(b["times"]), hl_frames=len(a["times"]),
                             mirrored_agree=bool(a["mirrored"] == b["mirrored"]), **(agree or {})))
    errors = np.array([r["shape_error"] for r in per_clip if "shape_error" in r])
    report = dict(
        clips=len(pairs), signers=len({r["signer"] for r in per_clip}),
        detection=dict(hl_share_of_video_frames=float(np.median([r["hl_hand_frames"] / r["video_frames"] for r in per_clip])),
                       hl_frames_over_holistic_frames=float(np.median([r["hl_frames"] / max(1, r["holistic_frames"])
                                                                        for r in per_clip]))),
        mirroring_agreement=float(np.mean([r["mirrored_agree"] for r in per_clip])),
        shape_error_palm_units=dict(median=float(np.median(errors)), p90=float(np.percentile(errors, 90)),
                                    mean_fingertips=float(np.median([r["shape_error_tips"] for r in per_clip
                                                                     if "shape_error_tips" in r]))),
        note="shape error: mean distance of landmarks 1-20 relative to the wrist, in palm units, on frames both "
             "trackers detected; a palm is about 1 unit")
    report["models"] = {}
    for text in args.run:
        name, checkpoint, calibration = parse_run(text)
        model, tokens, _ = load_model(checkpoint)
        scorer, calibrator = Scorer(model, tokens), LogisticCalibrator.load(calibration) if calibration else None
        held_out = set(calibrator.info.get("calibration_signers", [])) if calibrator and args.split == "validation" else set()
        keep = [(i, j) for i, j in pairs if str(hl.data["signers"][i]) not in held_out]
        out = {}
        for version, split, col in (("holistic", ref, 1), ("handlandmarker", hl, 0)):
            clips = [split[p[col]] for p in keep]
            out[version] = evaluate_condition(scorer, calibrator, clips, [p[1] for p in keep], args.seed)
        out["clips"] = len(keep)
        report["models"][name] = out
        print(name, json.dumps({v: dict(cer=round(out[v]["recognition"]["cer"], 4),
                                        **({k: round(out[v]["scoring"][k], 3) for k in
                                            ("word_auroc", "mean_score_correct", "correct_attempts_with_red")}
                                           if "scoring" in out[v] else {}))
                                for v in ("holistic", "handlandmarker")}))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(report, per_clip=per_clip), f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "models"}, indent=1))
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--clips", type=int, default=300)
    e.add_argument("--out", default="data/handlandmarker")
    e.add_argument("--max-side", type=int, default=1280, help="downscale frames like a 720p webcam (0 = full size)")
    e.add_argument("--num-hands", type=int, default=1, help="as web/app.js")
    e.add_argument("--keep-videos", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--hl", default="data/handlandmarker/validation.npz")
    c.add_argument("--run", action="append", default=[], metavar="NAME=RUN_DIR|CHECKPOINT[,CALIBRATION]")
    c.add_argument("--out", required=True)
    for p in (e, c):
        p.add_argument("--data", default="data/processed")
        p.add_argument("--split", default="validation", choices=("validation",),
                       help="validation only: the test split stays untouched until the final report")
        p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    extract(args) if args.command == "extract" else compare(args)


if __name__ == "__main__":
    main()
