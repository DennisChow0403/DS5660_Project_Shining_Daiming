"""Evaluate practice-mode scoring on validation clips with synthetic wrong attempts.

    python -m fingercoach.scoring.evaluate --checkpoint runs/conv/best.pt --data data/processed --out runs/conv/scoring

Uses the validation phrases made of letters and spaces (names and places, the
app's use case); the test split is never read. The validation signers are split
in two: the calibration half fits the temperature (likelihood of the true
labels), the word-score calibrator and the letter flag threshold, and every
reported number comes from the other half.

For each clip, its label is the correct attempt and each kind of synthetic
mistake (`negatives.KINDS`) adds one wrong attempt: the learner was asked for
the perturbed target but signed the label. Both levels are compared with a
decode-and-compare baseline (greedy transcript vs target):

- word: is the attempt wrong? AUROC / AUPRC / EER per mistake kind, and the
  calibration of the 0-100 score (ECE, Brier).
- letter: is the mistake localized? A mistake counts as found if a flagged
  letter lies in its error positions; precision is the share of flagged letters
  that lie in one. Diagnosis: the flag says the right "looked like" letter, or
  "missing" for a skipped letter. Swaps and extra letters are not diagnosable
  by one-letter tests; extra letters have no target letter to flag.

Writes calibration.json (`LogisticCalibrator.load`, with the temperature and
thresholds in `info`), report.json and examples.txt.

Final report: `--split test --final --calibration <validation run>/calibration.json`
freezes the temperature, thresholds and calibrator fitted on validation and
reports on every eligible test clip (all test signers); nothing is fitted.
"""
import argparse
import collections
import json
import os
import re
import time

import numpy as np

from .. import metrics
from ..data import fsboard
from ..models import load_model
from . import calibration as cal
from .core import FLAGGED, UNCLEAR_BELOW, Scorer, letter_statuses, log_likelihoods, score, temper
from .negatives import KINDS, Attempt, perturb

PHRASE = re.compile(r"[a-z ]*[a-z][a-z ]*")
LETTER_KINDS = ("substitute", "confusable", "skip", "swap")  # kinds with a wrong target letter
DIAGNOSABLE = ("substitute", "confusable", "skip")
FLAG_GRID = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 1e-6)


TEMPERATURES = tuple(round(t, 2) for t in np.arange(0.8, 4.01, 0.1))


def fit_temperature(log_probs, labels, tokens, grid=TEMPERATURES):
    """Temperature scaling (Guo et al., 2017) for CTC: the T on `grid` that minimizes the
    negative log-likelihood per character of the true labels. Returns (T, {T: NLL})."""
    index = {t: i for i, t in enumerate(tokens)}
    ids = [[index[c] for c in label] for label in labels]

    def nll(t):
        ll = np.array([log_likelihoods(temper(lp, t), [y])[0] for lp, y in zip(log_probs, ids)])
        ok = np.isfinite(ll)
        return float(-ll[ok].sum() / sum(len(y) for y, k in zip(ids, ok) if k))

    curve = {float(t): round(nll(t), 5) for t in grid}
    return min(curve, key=curve.get), curve


def diff_flags(target, hyp):
    """Target positions not matched exactly in a minimum-edit alignment of the transcript to the target."""
    n, m = len(target), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int64)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (target[i - 1] != hyp[j - 1]))
    flags, i, j = set(), n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (target[i - 1] != hyp[j - 1]):
            if target[i - 1] != hyp[j - 1]:
                flags.add(i - 1)
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            flags.add(i - 1)
            i -= 1
        else:
            j -= 1
    return flags


def attempt_rows(clips, indices, log_probs, tokens, seed, calibration_signers=()):
    """Score each clip's correct attempt and one synthetic wrong attempt per kind.

    clips: dicts with label and signer; indices: their positions in the split
    (with `seed`, they fix the random mistakes, so every model and condition
    gets the same attempts); log_probs: already tempered. Returns (rows,
    Counter of attempts too short to score, by kind).
    """
    rows, too_short = [], collections.Counter()
    for index, clip, lp in zip(indices, clips, log_probs):
        label = clip["label"]
        clip_rng = np.random.default_rng([seed, index])
        attempts = [Attempt("correct", label)] + [a for k in KINDS if (a := perturb(label, k, clip_rng))]
        half = "calibration" if clip["signer"] in calibration_signers else "evaluation"
        for a in attempts:
            r = score(lp, a.target, tokens, temperature=1.0)  # already tempered
            if not r["ok"]:
                too_short[a.kind] += 1
                continue
            rows.append(dict(clip=int(index), signer=clip["signer"], half=half, kind=a.kind, label=label,
                             target=a.target, errors=set(a.errors), looks_like=a.looks_like, decoded=r["decoded"],
                             features=r["features"],
                             letters=[{k: x[k] for k in ("char", "conf", "sub_margin", "del_margin", "looks_like")}
                                      for x in r["letters"]]))
    return rows, too_short


def detection(is_error, error_score):
    return dict(auroc=cal.auroc(is_error, error_score), auprc=cal.average_precision(is_error, error_score),
                eer=cal.equal_error_rate(is_error, error_score))


def word_level(rows, prob):
    """Detection of wrong attempts per mistake kind: likelihood features vs decode-and-compare."""
    detectors = {
        "calibrated_score": 1 - prob,
        "ll_per_char": -np.array([r["features"]["ll_per_char"] for r in rows]),
        "min_log_conf": -np.array([r["features"]["min_log_conf"] for r in rows]),
        "baseline_transcript_cer": np.array([metrics.edit_distance(r["decoded"], r["target"]) / len(r["target"])
                                             for r in rows]),
    }
    kinds = np.array([r["kind"] for r in rows])
    out = {}
    for kind in KINDS + ("all",):
        m = (kinds == "correct") | ((kinds != "correct") if kind == "all" else (kinds == kind))
        out[kind] = {name: detection(kinds[m] != "correct", s[m]) for name, s in detectors.items()}
        out[kind]["n_wrong"] = int((m & (kinds != "correct")).sum())
    return out


def tested(r):
    return {i for i, x in enumerate(r["letters"]) if x["conf"] is not None}


def letter_level(rows, flags_of):
    """Localization, diagnosis and false alarms for one way of flagging letters.

    flags_of(row) -> (flagged positions, statuses or None).
    """
    found, diagnosed = collections.defaultdict(list), collections.defaultdict(list)
    n_flags = n_true_flags = n_tested_correct = n_flags_correct = 0
    any_flag_correct = []
    for r in rows:
        if r["kind"] not in ("correct",) + LETTER_KINDS:
            continue
        flagged, status = flags_of(r)
        n_flags += len(flagged)
        n_true_flags += len(flagged & r["errors"])
        if r["kind"] == "correct":
            n_tested_correct += len(tested(r))
            n_flags_correct += len(flagged)
            any_flag_correct.append(bool(flagged))
            continue
        hit = sorted(flagged & r["errors"])
        found[r["kind"]].append(bool(hit))
        if hit and status is not None and r["kind"] in DIAGNOSABLE:
            i = hit[0]
            expected = r["looks_like"].get(i)
            diagnosed[r["kind"]].append(status[i] == "wrong" and r["letters"][i]["looks_like"] == expected
                                        if expected else status[i] == "missing")
    precision = n_true_flags / max(1, n_flags)
    recall = float(np.mean([v for k in LETTER_KINDS for v in found[k]]))
    out = dict(precision=precision, recall=recall,
               f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
               recall_by_kind={k: float(np.mean(found[k])) for k in LETTER_KINDS},
               false_flags_per_letter_on_correct=n_flags_correct / max(1, n_tested_correct),
               correct_attempts_with_any_flag=float(np.mean(any_flag_correct)))
    if diagnosed:
        out["diagnosis_accuracy"] = {k: float(np.mean(v)) for k, v in diagnosed.items()}
    return out


def scorer_flags(flag_below, unclear_below=UNCLEAR_BELOW, suppress_spillover=True):
    def flags_of(r):
        status = letter_statuses(r["letters"], flag_below, unclear_below, suppress_spillover)
        return {i for i, s in enumerate(status) if s in FLAGGED}, status
    return flags_of


def baseline_flags(r):
    return diff_flags(r["target"], r["decoded"]) & tested(r), None


def letter_auroc(rows):
    """Per tested letter: does 1 - conf rank wrong letters above right ones?"""
    err, conf = [], []
    for r in rows:
        if r["kind"] in ("correct",) + LETTER_KINDS:
            for i in sorted(tested(r)):
                err.append(i in r["errors"])
                conf.append(r["letters"][i]["conf"])
    return dict(auroc=cal.auroc(err, 1 - np.array(conf)), auprc=cal.average_precision(err, 1 - np.array(conf)))


def render(r, prob, status):
    marks = {"ok": "{}", "unclear": "{}?", "wrong": "[{}->{}]", "missing": "[{}-]"}
    letters = "".join(marks[s].format(x["char"], x["looks_like"]) for x, s in zip(r["letters"], status))
    return (f"{r['kind']:<10} score {100 * prob:5.1f}  target {r['target']!r}  signed {r['label']!r}  "
            f"read {r['decoded']!r}\n           letters {letters}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default="data/processed", help="folder with validation.npz (and test.npz)")
    ap.add_argument("--split", default="validation", choices=("validation", "test"))
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--calibration", help="frozen calibration.json from a validation run: score every eligible clip "
                    "with its temperature, thresholds and calibrator instead of fitting them (required for test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-clips", type=int, default=0, help="random subset of the eligible clips (0 = all)")
    ap.add_argument("--unclear-below", type=float, default=UNCLEAR_BELOW)
    ap.add_argument("--temperature", default="auto",
                    help='"auto" fits it by likelihood on the calibration signers; or a number (1 = none)')
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.split == "test" and not (args.final and args.calibration):
        ap.error("the test split is for the final report only: pass --final and a frozen --calibration")
    frozen = cal.LogisticCalibrator.load(args.calibration) if args.calibration else None
    if frozen is not None:
        args.unclear_below = frozen.info.get("unclear_below", args.unclear_below)
    start = time.time()
    rng = np.random.default_rng(args.seed)

    model, tokens, config = load_model(args.checkpoint)
    scorer = Scorer(model, tokens)
    split = fsboard.ProcessedSplit(os.path.join(args.data, f"{args.split}.npz"))
    labels, signers, sensitive = (split.data[k] for k in ("labels", "signers", "sensitive"))
    keep = [i for i in range(len(split)) if PHRASE.fullmatch(str(labels[i])) and not sensitive[i]]
    if args.max_clips and args.max_clips < len(keep):
        keep = sorted(rng.choice(keep, args.max_clips, replace=False).tolist())
    order = rng.permutation(sorted(set(signers[keep].tolist())))
    if frozen is None:
        calibration_signers = set(order[:len(order) // 2].tolist())
    else:  # nothing is fitted; on validation, still report only the signers the frozen calibration did not use
        calibration_signers = set(frozen.info.get("calibration_signers", [])) if args.split == "validation" else set()
    clips = [split[i] for i in keep]
    log_probs = scorer.log_probs([c["landmarks"] for c in clips])
    nll_curve = None
    if frozen is not None:
        temperature = frozen.info.get("temperature", 1.0)
    elif args.temperature == "auto":
        fit = [i for i, c in enumerate(clips) if c["signer"] in calibration_signers]
        temperature, nll_curve = fit_temperature([log_probs[i] for i in fit], [clips[i]["label"] for i in fit], tokens)
    else:
        temperature = float(args.temperature)
    log_probs = [temper(lp, temperature) for lp in log_probs]

    rows, too_short = attempt_rows(clips, keep, log_probs, tokens, args.seed, calibration_signers)
    scored = time.time() - start
    fit_rows = [r for r in rows if r["half"] == "calibration"]
    eval_rows = [r for r in rows if r["half"] == "evaluation"]

    if frozen is None:
        # Letter flag threshold: best localization F1 on the calibration signers.
        sweep_fit = {t: letter_level(fit_rows, scorer_flags(t, args.unclear_below))["f1"] for t in FLAG_GRID}
        flag_below = max(FLAG_GRID, key=sweep_fit.get)
    else:
        sweep_fit, flag_below = None, frozen.info["flag_below"]

    def weights(subset):
        """Each clip's correct attempt weighs 1 and its wrong attempts 1 in total (a 50% prior)."""
        wrong = collections.Counter(r["clip"] for r in subset if r["kind"] != "correct")
        return np.array([1.0 if r["kind"] == "correct" else 1.0 / wrong[r["clip"]] for r in subset])

    os.makedirs(args.out, exist_ok=True)
    if frozen is None:
        calibrator = cal.LogisticCalibrator.fit(
            [r["features"] for r in fit_rows], [r["kind"] == "correct" for r in fit_rows],
            sample_weight=weights(fit_rows),
            info=dict(temperature=temperature, flag_below=flag_below, unclear_below=args.unclear_below,
                      checkpoint=args.checkpoint,
                      calibration_signers=sorted(calibration_signers),
                      note="P(correct) with equal weight on correct and wrong attempts (50% prior)"))
        calibrator.save(os.path.join(args.out, "calibration.json"))
    else:
        calibrator = frozen

    prob = calibrator.prob([r["features"] for r in eval_rows])
    correct = np.array([r["kind"] == "correct" for r in eval_rows])
    w = weights(eval_rows)
    report = dict(
        checkpoint=args.checkpoint, model=config["model"], split=args.split, frozen_calibration=args.calibration,
        seed=args.seed, temperature=temperature,
        nll_per_char_by_temperature=nll_curve,
        clips=dict(eligible=len(keep), calibration=sum(r["kind"] == "correct" for r in fit_rows),
                   evaluation=int(correct.sum()), unscorable_too_short=dict(too_short)),
        signers=dict(calibration=sorted(calibration_signers),
                     evaluation=sorted(set(signers[keep].tolist()) - calibration_signers)),
        recognition=metrics.evaluate([r["label"] for r in eval_rows if r["kind"] == "correct"],
                                     [r["decoded"] for r in eval_rows if r["kind"] == "correct"])["overall"],
        word=word_level(eval_rows, prob),
        calibration=dict(ece=cal.expected_calibration_error(prob, correct, w), brier=cal.brier_score(prob, correct, w),
                         accuracy_at_50=float(np.average((prob >= 0.5) == correct, weights=w)),
                         mean_score_correct=float(100 * prob[correct].mean()),
                         mean_score_wrong=float(100 * prob[~correct].mean())),
        letter=dict(
            flag_below=flag_below, unclear_below=args.unclear_below, per_letter=letter_auroc(eval_rows),
            scorer=letter_level(eval_rows, scorer_flags(flag_below, args.unclear_below)),
            scorer_without_spillover_suppression=letter_level(
                eval_rows, scorer_flags(flag_below, args.unclear_below, suppress_spillover=False)),
            baseline_transcript_diff=letter_level(eval_rows, baseline_flags),
            sweep_calibration_f1=sweep_fit,
            sweep_evaluation={t: {k: v for k, v in letter_level(eval_rows, scorer_flags(t, args.unclear_below)).items()
                                  if k in ("precision", "recall", "f1", "correct_attempts_with_any_flag")}
                              for t in FLAG_GRID}),
        seconds=dict(scoring=round(scored, 1), total=round(time.time() - start, 1)),
    )
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "examples.txt"), "w") as f:
        f.write(f"Evaluation signers only. Marks: x? unclear, [x->y] looked like y, [x-] missing "
                f"(flag_below {flag_below}, unclear_below {args.unclear_below}).\n\n")
        shown = collections.Counter()
        for r, p in zip(eval_rows, prob):
            if shown[r["kind"]] < 10 and r["clip"] % 7 == 0:
                shown[r["kind"]] += 1
                f.write(render(r, p, letter_statuses(r["letters"], flag_below, args.unclear_below)) + "\n")
    print(json.dumps({k: report[k] for k in ("clips", "recognition", "calibration", "seconds")}))
    print(json.dumps({k: {d: round(m["auroc"], 3) for d, m in v.items() if isinstance(m, dict)}
                      for k, v in report["word"].items()}))
    print(json.dumps({k: v for k, v in report["letter"].items() if not k.startswith("sweep")}, indent=1))


if __name__ == "__main__":
    main()
