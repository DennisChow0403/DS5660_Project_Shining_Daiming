"""Robustness of recognition and practice-mode scoring to signing speed and camera frame rate.

    python -m fingercoach.robustness \
        --run A=runs/kaggle/conformer-30ep --run B=runs/kaggle/bigru-30ep --out results/robustness-val.json

A run folder holds run/best.pt and scoring/calibration.json (from
fingercoach.scoring.evaluate); `--run NAME=CHECKPOINT,CALIBRATION` also works.

Each condition changes the stage-1 landmarks of every clip, as if the learner
had signed differently or the camera had recorded differently, then reruns the
recognizer and the scorer:

- speed s (default 0.5-1.5): the clip played s times faster (augment.stretch).
  Training augmentation covers 0.8-1.2; FSboard signers spell about 3 letters
  per second, learners are usually slower.
- fps f (default 15, 24): a camera recording at f frames per second (the source
  frame nearest each 1/f tick), then resampled to 30 fps exactly as the server
  does for a webcam (preprocess.resample).

Clips: validation phrases of letters and spaces (names and places, the app's
use case) from the evaluation signers, i.e. the validation signers that the
calibration did not use (calibration.json lists those), so the temperature,
word-score calibrator and letter threshold stay out of sample. Reported per
model and condition:

- recognition: CER with a signer-bootstrap 95% interval, exact match;
- scoring, on the synthetic wrong attempts of fingercoach.scoring.evaluate:
  word AUROC of the calibrated score, mean score of correct attempts, letter
  localization F1, the share of correct attempts with a red letter, and the
  attempts too short to score.

The test split needs --split test --final.
"""
import argparse
import json
import os
import time

import numpy as np

from . import metrics
from .ctc import greedy_decode
from .data import fsboard, preprocess
from .data.augment import stretch
from .evaluate import bootstrap_cer, interval
from .models import load_model
from .scoring import LogisticCalibrator, Scorer, temper
from .scoring.evaluate import PHRASE, attempt_rows, letter_level, scorer_flags, word_level

SPEEDS = (0.5, 0.75, 1.25, 1.5)
FPS = (15, 24)


def change_fps(landmarks, times, fps, target_fps=preprocess.TARGET_FPS):
    """Simulate a camera at `fps`, then resample to `target_fps` as the server does.

    The camera keeps the source frame nearest each 1/fps tick; ticks without a
    detected source frame within half a source frame stay gaps. Returns
    (landmarks, times) on the server's `target_fps` grid.
    """
    x = np.asarray(landmarks, np.float32)
    t = np.asarray(times, np.float64)
    ticks = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    after = np.clip(np.searchsorted(t, ticks), 0, len(t) - 1)
    before = np.clip(after - 1, 0, len(t) - 1)
    nearest = np.where(np.abs(t[before] - ticks) <= np.abs(t[after] - ticks), before, after)
    keep = np.abs(t[nearest] - ticks) <= 0.5 / target_fps + 1e-6
    cam_x, cam_t = x[nearest[keep]], ticks[keep]
    frames = np.round((cam_t - cam_t[0]) * fps).astype(np.int64)
    frames, first = np.unique(frames, return_index=True)
    src, new_t = preprocess.resample(frames, fps, target_fps)
    return cam_x[first][src], (new_t + cam_t[0]).astype(np.float32)


def conditions(speeds=SPEEDS, fps=FPS):
    """name -> transform(landmarks, times) -> (landmarks, times); "original" first."""
    out = {"original": lambda x, t: (x, t)}
    out.update({f"speed {s:g}x": (lambda s: lambda x, t: stretch(x, t, s))(s) for s in speeds})
    out.update({f"{f:g} fps": (lambda f: lambda x, t: change_fps(x, t, f))(f) for f in fps})
    return out


def evaluate_condition(scorer, calibrator, clips, indices, seed, rounds=1000):
    """Recognition and scoring metrics for one model on (already transformed) clips."""
    log_probs = scorer.log_probs([c["landmarks"] for c in clips])
    hyps = [greedy_decode(lp[None], np.array([len(lp)]), scorer.tokens)[0] for lp in log_probs]
    refs = [c["label"] for c in clips]
    report = metrics.evaluate(refs, hyps)["overall"]
    dist = np.array([[metrics.edit_distance(r, h) for r, h in zip(refs, hyps)]], np.float64)
    length = np.array([len(r) for r in refs], np.float64)
    report["cer_ci95"] = interval(bootstrap_cer(dist, length, np.array([c["signer"] for c in clips]), rounds, seed)[:, 0])
    report["frames_per_char"] = float(np.median([len(c["landmarks"]) / len(c["label"]) for c in clips]))
    if calibrator is None:
        return dict(recognition=report)
    info = calibrator.info
    tempered = [temper(lp, info.get("temperature", 1.0)) for lp in log_probs]
    rows, too_short = attempt_rows(clips, indices, tempered, scorer.tokens, seed)
    prob = calibrator.prob([r["features"] for r in rows])
    correct = np.array([r["kind"] == "correct" for r in rows])
    word = word_level(rows, prob)
    letter = letter_level(rows, scorer_flags(info["flag_below"], info.get("unclear_below", 0.8)))
    return dict(recognition=report, scoring=dict(
        word_auroc=word["all"]["calibrated_score"]["auroc"],
        word_auroc_by_kind={k: v["calibrated_score"]["auroc"] for k, v in word.items() if k != "all"},
        baseline_word_auroc=word["all"]["baseline_transcript_cer"]["auroc"],
        mean_score_correct=float(100 * prob[correct].mean()), mean_score_wrong=float(100 * prob[~correct].mean()),
        letter_f1=letter["f1"], letter_precision=letter["precision"], letter_recall=letter["recall"],
        correct_attempts_with_red=letter["correct_attempts_with_any_flag"],
        unscorable_too_short=dict(too_short)))


def parse_run(text):
    name, spec = text.split("=", 1)
    if "," in spec:
        checkpoint, calibration = spec.split(",", 1)
    elif os.path.isdir(spec):
        checkpoint, calibration = os.path.join(spec, "run", "best.pt"), os.path.join(spec, "scoring", "calibration.json")
    else:
        checkpoint, calibration = spec, None
    return name, checkpoint, calibration if calibration and os.path.exists(calibration) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR|CHECKPOINT[,CALIBRATION]")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--split", default="validation", choices=("validation", "test"))
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speeds", type=float, nargs="*", default=SPEEDS)
    ap.add_argument("--fps", type=float, nargs="*", default=FPS)
    ap.add_argument("--all-signers", action="store_true",
                    help="also use the calibration signers (in-sample for scoring; recognition is unaffected)")
    ap.add_argument("--max-clips", type=int, default=0, help="random subset (0 = all), for a quick check")
    ap.add_argument("--rounds", type=int, default=1000, help="signer bootstrap rounds")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("the test split is for the final report only: pass --final to confirm")

    runs = [parse_run(r) for r in args.run]
    models = {}
    for name, checkpoint, calibration in runs:
        model, tokens, config = load_model(checkpoint)
        models[name] = (Scorer(model, tokens), LogisticCalibrator.load(calibration) if calibration else None, config)
    held_out = set()
    for _, calibrator, _ in models.values():
        if calibrator is not None and args.split == "validation" and not args.all_signers:
            held_out |= set(calibrator.info.get("calibration_signers", []))

    split = fsboard.ProcessedSplit(os.path.join(args.data, f"{args.split}.npz"))
    labels, signers, sensitive = (split.data[k] for k in ("labels", "signers", "sensitive"))
    keep = [i for i in range(len(split))
            if PHRASE.fullmatch(str(labels[i])) and not sensitive[i] and str(signers[i]) not in held_out]
    if args.max_clips and args.max_clips < len(keep):
        keep = sorted(np.random.default_rng(args.seed).choice(keep, args.max_clips, replace=False).tolist())
    originals = [split[i] for i in keep]
    print(f"{len(keep)} clips from {len(set(signers[keep].tolist()))} signers "
          f"({len(held_out)} calibration signers left out)", flush=True)

    results = {name: {} for name in models}
    for cond, transform in conditions(args.speeds, args.fps).items():
        clips = []
        for c in originals:
            landmarks, times = transform(c["landmarks"], c["times"])
            clips.append(dict(c, landmarks=np.asarray(landmarks, np.float32), times=times))
        for name, (scorer, calibrator, _) in models.items():
            start = time.time()
            r = evaluate_condition(scorer, calibrator, clips, keep, args.seed, args.rounds)
            r["seconds"] = round(time.time() - start, 1)
            results[name][cond] = r
            s = r.get("scoring", {})
            print(f"{name:>10} {cond:>12}: CER {r['recognition']['cer']:.4f} "
                  f"[{r['recognition']['cer_ci95'][0]:.4f}, {r['recognition']['cer_ci95'][1]:.4f}]"
                  + (f", word AUROC {s['word_auroc']:.3f}, letter F1 {s['letter_f1']:.3f}, "
                     f"correct score {s['mean_score_correct']:.1f}, red on correct {s['correct_attempts_with_red']:.3f}"
                     if s else "") + f" ({r['seconds']:.0f} s)", flush=True)

    summary = dict(split=args.split, clips=len(keep), signers=sorted(set(signers[keep].tolist())),
                   calibration_signers_left_out=sorted(held_out), bootstrap_rounds=args.rounds, seed=args.seed,
                   models={name: dict(checkpoint=ckpt, calibration=calib, model=models[name][2]["model"],
                                      model_args=models[name][2]["model_args"], conditions=results[name])
                           for name, ckpt, calib in runs})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
