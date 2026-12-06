"""Error analysis of recognizer transcripts: which letters fail, and how.

    python -m fingercoach.error_analysis --predictions results/recognition-val.predictions.csv \
        --model A --out results/errors-val-A.json --plot results/confusion-val-A.png

Reads the per-clip transcripts written by fingercoach.evaluate (columns clip,
signer, collection, label, then one column per model). Each transcript is
aligned to its label by minimum edit distance, as in CER, which gives for every
reference character: read correctly, substituted (by which character) or
deleted; plus inserted characters. Reported:

- per letter a-z: recall (share of its occurrences read correctly), precision
  (share of the aligned predictions of it that were right) and F1; macro-F1;
- the most frequent substitutions, and the share between known look-alike
  handshapes (scoring.negatives.LOOKALIKE_PAIRS);
- deletions of a letter that repeats its neighbor ("ll", "ss") against other
  letters: CTC needs a blank between repeated letters, a known weak spot;
- CER by signer (the spread across held-out signers) and by phrase collection.
"""
import argparse
import collections
import csv
import json
import os
import string

import numpy as np

from .scoring.negatives import LOOKALIKE_PAIRS

LETTERS = string.ascii_lowercase
DELETED = "∅"  # hypothesis side of a deletion
LOOKALIKES = {frozenset(p) for p in LOOKALIKE_PAIRS}


def align(ref, hyp):
    """Minimum-edit alignment: list of (reference char or None, hypothesis char or None)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int64)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            pairs.append((ref[i - 1], None))
            i -= 1
        else:
            pairs.append((None, hyp[j - 1]))
            j -= 1
    return pairs[::-1]


def is_double(ref, i):
    return (i > 0 and ref[i - 1] == ref[i]) or (i + 1 < len(ref) and ref[i + 1] == ref[i])


def analyze(refs, hyps, signers=None, collections_=None, top=20):
    confusion = collections.Counter()  # (reference letter, hypothesis char or DELETED) -> count
    inserted = collections.Counter()
    double = dict(single=[0, 0], double=[0, 0])  # [deleted, total] for letters
    for ref, hyp in zip(refs, hyps):
        i = 0
        for r, h in align(ref, hyp):
            if r is None:
                inserted[h] += 1
                continue
            if r in LETTERS:
                confusion[r, DELETED if h is None else h] += 1
                kind = "double" if is_double(ref, i) else "single"
                double[kind][0] += h is None
                double[kind][1] += 1
            i += 1
    per_letter = {}
    for c in LETTERS:
        total = sum(v for (r, _), v in confusion.items() if r == c)
        correct = confusion[c, c]
        predicted = sum(v for (_, h), v in confusion.items() if h == c) + inserted[c]
        recall = correct / total if total else float("nan")
        precision = correct / predicted if predicted else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        per_letter[c] = dict(count=total, recall=recall, precision=precision, f1=f1,
                             deleted=confusion[c, DELETED] / total if total else float("nan"))
    subs = collections.Counter({(r, h): v for (r, h), v in confusion.items() if h not in (r, DELETED)})
    letter_subs = sum(v for (r, h), v in subs.items() if h in LETTERS)
    lookalike = sum(v for (r, h), v in subs.items() if frozenset((r, h)) in LOOKALIKES)
    report = dict(
        letters=sum(p["count"] for p in per_letter.values()),
        macro_f1=float(np.nanmean([p["f1"] for p in per_letter.values() if p["count"]])),
        per_letter=per_letter,
        top_substitutions=[dict(reference=r, read_as=h, count=v, share_of_reference=v / per_letter[r]["count"])
                           for (r, h), v in subs.most_common(top)],
        lookalike_share_of_letter_substitutions=lookalike / letter_subs if letter_subs else float("nan"),
        letter_errors=dict(substituted=sum(subs.values()), deleted=sum(confusion[c, DELETED] for c in LETTERS),
                           inserted_letters=sum(inserted[c] for c in LETTERS)),
        double_letters={k: dict(deletion_rate=v[0] / v[1] if v[1] else float("nan"), letters=v[1])
                        for k, v in double.items()},
        confusion={f"{r}>{h}": v for (r, h), v in sorted(confusion.items())},
    )
    for name, groups in (("by_signer", signers), ("by_collection", collections_)):
        if groups is None:
            continue
        edits, length = collections.Counter(), collections.Counter()
        for ref, hyp, g in zip(refs, hyps, groups):
            edits[g] += sum(r != h for r, h in align(ref, hyp))
            length[g] += len(ref)
        report[name] = {g: dict(cer=edits[g] / length[g], characters=length[g]) for g in sorted(length)}
    return report


def confusion_matrix(report, letters=LETTERS):
    """Row-normalized matrix [26, 27]: share of each reference letter read as each letter (last column: deleted)."""
    cols = list(letters) + [DELETED]
    m = np.zeros((len(letters), len(cols)))
    for key, v in report["confusion"].items():
        r, h = key.split(">")
        if r in letters and h in cols:
            m[letters.index(r), cols.index(h)] += v
    return m / np.maximum(m.sum(1, keepdims=True), 1), cols


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions", required=True, help="<out>.predictions.csv from fingercoach.evaluate")
    ap.add_argument("--model", required=True, help="column name of the model in the CSV")
    ap.add_argument("--letters-only", action="store_true", help="only phrases of letters and spaces")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot", help="also draw the confusion matrix to this PNG")
    args = ap.parse_args()
    with open(args.predictions, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.model not in rows[0]:
        ap.error(f"no column {args.model!r}; columns: {list(rows[0])}")
    if args.letters_only:
        rows = [r for r in rows if set(r["label"]) <= set(LETTERS + " ")]
    report = analyze([r["label"] for r in rows], [r[args.model] for r in rows], [r["signer"] for r in rows],
                     [r["collection"] for r in rows])
    report.update(model=args.model, predictions=args.predictions, clips=len(rows), letters_only=args.letters_only)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    worst = sorted((p["f1"], c) for c, p in report["per_letter"].items() if p["count"])[:8]
    print(f"{args.model}: {report['clips']} clips, {report['letters']} letters, macro-F1 {report['macro_f1']:.3f}")
    print("lowest F1:", ", ".join(f"{c} {f:.3f}" for f, c in worst))
    print("top substitutions:", ", ".join(f"{s['reference']}→{s['read_as']} {s['count']}"
                                          for s in report["top_substitutions"][:10]))
    print(f"look-alike share of letter substitutions: {report['lookalike_share_of_letter_substitutions']:.2f}")
    d = report["double_letters"]
    print(f"deletion rate: double letters {d['double']['deletion_rate']:.3f} ({d['double']['letters']}), "
          f"single {d['single']['deletion_rate']:.3f}")
    cers = [v["cer"] for v in report["by_signer"].values()]
    print(f"CER by signer: min {min(cers):.4f}, median {np.median(cers):.4f}, max {max(cers):.4f}")
    if args.plot:
        from .plots import plot_confusion
        plot_confusion(report, args.plot)
        print(f"wrote {args.plot}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
