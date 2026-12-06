#!/usr/bin/env python3
"""Webcam sanity check: rescore recorded webcam attempts with one or more models.

Record attempts with the local demo (landmarks only, never video):

    python -m server.app --record-dir data/webcam      # then spell words in the browser

Each attempt is saved as data/webcam/<time>-<target>-<id>.json. By default the
attempt is assumed to spell its target correctly. For a deliberate mistake, add
"signed": "<what you actually spelled>" to that file (e.g. target "hello",
signed "hallo"). Then:

    python scripts/webcam_check.py --dir data/webcam --run A=runs/kaggle/conformer-30ep \
        --run B=runs/kaggle/bigru-30ep --out results/webcam-check.json

Per model: CER of the transcript against what was signed, exact match, mean
word score and the share of attempts with a red letter among correct attempts,
and for deliberate one-letter substitutions whether the red letter is at the
mistake and names the signed letter. Unscorable attempts (no hand, hand out of
view, too short) are counted. A sanity check of a few dozen words by one
person, not an evaluation.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fingercoach import metrics  # noqa: E402
from fingercoach.data import preprocess  # noqa: E402
from fingercoach.models import load_model  # noqa: E402
from fingercoach.robustness import parse_run  # noqa: E402
from fingercoach.scoring import LogisticCalibrator, Scorer, check_quality  # noqa: E402
from server.app import Frame, frames_to_hands  # noqa: E402

FLAGGED = ("wrong", "missing")


def load_attempts(folder):
    attempts = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        frames = [Frame(**fr) for fr in rec["frames"]]
        attempts.append(dict(file=os.path.basename(path), target=rec["target"],
                             signed=rec.get("signed", rec["target"]).strip().lower(), frames=frames))
    return attempts


def preprocess_attempt(a, stride):
    hands, label, fps, num_hand = frames_to_hands(a["frames"])
    reason = check_quality(len(a["frames"]), num_hand, a["target"], stride)
    clip = None if reason else preprocess.normalize_clip(hands, fps=fps, hand=label)
    return clip, reason or (None if clip else "no_hand"), fps


def substitution(target, signed):
    """(position, signed letter) if `signed` differs from `target` in exactly one letter, else None."""
    if len(target) != len(signed):
        return None
    diff = [i for i, (a, b) in enumerate(zip(target, signed)) if a != b]
    return (diff[0], signed[diff[0]]) if len(diff) == 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="data/webcam")
    ap.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR|CHECKPOINT[,CALIBRATION]")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    attempts = load_attempts(args.dir)
    if not attempts:
        sys.exit(f"no attempts in {args.dir}: run python -m server.app --record-dir {args.dir} and spell some words")
    report = dict(attempts=len(attempts), models={})
    for text in args.run:
        name, checkpoint, calibration = parse_run(text)
        model, tokens, _ = load_model(checkpoint)
        scorer = Scorer(model, tokens, LogisticCalibrator.load(calibration) if calibration else None)
        rows, unscorable = [], {}
        for a in attempts:
            clip, reason, fps = preprocess_attempt(a, scorer.stride)
            if clip is None:
                unscorable[a["file"]] = reason
                continue
            r = scorer(clip.landmarks, clip.times, a["target"])
            if not r["ok"]:
                unscorable[a["file"]] = r["reason"]
                continue
            status = [x["status"] for x in r["letters"]]
            rows.append(dict(file=a["file"], target=a["target"], signed=a["signed"], decoded=r["decoded"],
                             score=r["score"], fps=round(fps, 1), status=status,
                             looks_like=[x["looks_like"] for x in r["letters"]],
                             red=[i for i, s in enumerate(status) if s in FLAGGED]))
        correct = [r for r in rows if r["signed"] == r["target"]]
        subs = [(r, substitution(r["target"], r["signed"])) for r in rows if r["signed"] != r["target"]]
        subs = [(r, s) for r, s in subs if s]
        summary = dict(
            scored=len(rows), unscorable=unscorable,
            cer_vs_signed=metrics.evaluate([r["signed"] for r in rows], [r["decoded"] for r in rows])["overall"],
            correct_attempts=dict(
                n=len(correct),
                mean_score=float(np.mean([r["score"] for r in correct])) if correct and correct[0]["score"] is not None else None,
                with_red_letter=float(np.mean([bool(r["red"]) for r in correct])) if correct else None),
            deliberate_substitutions=dict(
                n=len(subs),
                found=float(np.mean([s[0] in r["red"] for r, s in subs])) if subs else None,
                diagnosed=float(np.mean([s[0] in r["red"] and r["looks_like"][s[0]] == s[1] for r, s in subs]))
                if subs else None),
            attempts=rows)
        report["models"][name] = summary
        print(name, json.dumps({k: v for k, v in summary.items() if k != "attempts"}))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
