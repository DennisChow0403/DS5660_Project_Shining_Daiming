"""Compare recognizers on a full split with signer-level bootstrap confidence intervals.

    python -m fingercoach.evaluate --checkpoint conv=runs/kaggle/conv-30ep/run/best.pt \
        --checkpoint conformer=runs/kaggle/conformer-30ep/run/best.pt --out results/recognition-val.json

Clips from one signer are correlated, so confidence intervals resample signers
(with replacement) rather than clips. With two or more models, every pair is
also compared on the same bootstrap samples (a paired comparison). Uses the
validation split; the test split needs --final and is meant to be run once, for
the final report. Per-clip transcripts go to <out>.predictions.csv for error analysis.
"""
import argparse
import csv
import json
import os
import re
import time

import numpy as np

from . import metrics
from .ctc import greedy_decode
from .data import fsboard
from .models import load_model
from .scoring import Scorer

LETTERS_ONLY = re.compile(r"[a-z ]+")


def transcribe(checkpoint, split):
    model, tokens, config = load_model(checkpoint)
    scorer = Scorer(model, tokens)
    start = time.time()
    log_probs = scorer.log_probs([split[i]["landmarks"] for i in range(len(split))])
    hyps = [greedy_decode(lp[None], np.array([len(lp)]), tokens)[0] for lp in log_probs]
    return hyps, config, time.time() - start


def bootstrap_cer(dist, length, signers, rounds, seed):
    """Corpus CER for `rounds` resamplings of signers: [rounds] array per row of `dist` [M, N]."""
    names, inverse = np.unique(signers, return_inverse=True)
    per_signer_dist = np.stack([np.bincount(inverse, d, len(names)) for d in dist])  # [M, S]
    per_signer_len = np.bincount(inverse, length, len(names))
    picks = np.random.default_rng(seed).integers(0, len(names), size=(rounds, len(names)))
    counts = np.stack([np.bincount(p, minlength=len(names)) for p in picks])  # [rounds, S]
    return (counts @ per_signer_dist.T) / (counts @ per_signer_len)[:, None]  # [rounds, M]


def interval(samples):
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--split", default="validation", choices=("validation", "test"))
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--out", required=True, help="JSON summary; per-clip predictions go next to it")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("the test split is for the final report only: pass --final to confirm")

    split = fsboard.ProcessedSplit(os.path.join(args.data, f"{args.split}.npz"))
    refs = [str(x) for x in split.data["labels"]]
    signers = split.data["signers"].astype(str)
    letters_only = np.array([bool(LETTERS_ONLY.fullmatch(r)) for r in refs])
    length = np.array([len(r) for r in refs], np.float64)
    names, results, dists, hyps_by_model = [], {}, [], {}
    for item in args.checkpoint:
        name, path = item.split("=", 1)
        hyps, config, seconds = transcribe(path, split)
        dist = np.array([metrics.edit_distance(r, h) for r, h in zip(refs, hyps)], np.float64)
        names.append(name)
        dists.append(dist)
        hyps_by_model[name] = hyps
        report = metrics.evaluate(refs, hyps, groups=[str(g) for g in split.data["collections"]])
        report.update(checkpoint=path, model=config["model"], model_args=config["model_args"], params=config.get("params"),
                      epochs=config.get("epochs"), augmentation=config.get("augmentation"),
                      cpu_seconds=round(seconds, 1))
        results[name] = report
        print(f"{name}: CER {report['overall']['cer']:.4f}, exact {report['overall']['exact']:.4f}, "
              f"letters-only CER {report['letters_only']['cer']:.4f} ({seconds:.0f} s)", flush=True)

    dist = np.stack(dists)
    boot = bootstrap_cer(dist, length, signers, args.rounds, args.seed)
    boot_letters = bootstrap_cer(dist[:, letters_only], length[letters_only], signers[letters_only], args.rounds, args.seed)
    for m, name in enumerate(names):
        results[name]["overall"]["cer_ci95"] = interval(boot[:, m])
        results[name]["letters_only"]["cer_ci95"] = interval(boot_letters[:, m])
    paired = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            diff = boot[:, a] - boot[:, b]
            paired[f"{names[a]} - {names[b]}"] = dict(
                cer_difference=float(results[names[a]]["overall"]["cer"] - results[names[b]]["overall"]["cer"]),
                ci95=interval(diff), share_of_samples_where_first_is_better=float(np.mean(diff < 0)))
    summary = dict(split=args.split, clips=len(refs), signers=int(len(np.unique(signers))), bootstrap_rounds=args.rounds,
                   note="CER is corpus-level (total edits / total characters); intervals resample signers",
                   models=results, paired=paired)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.splitext(args.out)[0] + ".predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "signer", "collection", "label"] + names)
        for i, ref in enumerate(refs):
            writer.writerow([split.data["clips"][i], signers[i], split.data["collections"][i], ref]
                            + [hyps_by_model[n][i] for n in names])
    for name in names:
        o = results[name]["overall"]
        print(f"{name}: CER {o['cer']:.4f} [{o['cer_ci95'][0]:.4f}, {o['cer_ci95'][1]:.4f}]")
    for pair, p in paired.items():
        print(f"{pair}: {p['cer_difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
