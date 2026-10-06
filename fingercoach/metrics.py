"""Recognition metrics.

CER is reported two ways:
- `cer`: corpus-level, total edit distance / total reference length. 1 - cer is
  the Kaggle competition's normalized Levenshtein score and the "letter accuracy"
  reported by OpenFS.
- `cer_mean`: mean of per-clip CER (TensorFlow's normalized edit_distance, as in
  the FSboard paper, assuming it averages per clip).
"""
import collections
import re

import numpy as np

LETTERS_ONLY = re.compile(r"[a-z ]+")


def edit_distance(a, b):
    """Levenshtein distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _summary(refs, hyps):
    dist = np.array([edit_distance(r, h) for r, h in zip(refs, hyps)])
    lens = np.array([len(r) for r in refs])
    return dict(n=len(refs), cer=float(dist.sum() / max(1, lens.sum())),
                cer_mean=float(np.mean(dist / np.maximum(1, lens))) if len(refs) else float("nan"),
                exact=float(np.mean([r == h for r, h in zip(refs, hyps)])) if len(refs) else float("nan"))


def evaluate(refs, hyps, groups=None):
    """Overall metrics, plus per group (e.g. FSboard collection) and on letters-only phrases."""
    report = dict(overall=_summary(refs, hyps))
    letters = [i for i, r in enumerate(refs) if LETTERS_ONLY.fullmatch(r)]
    report["letters_only"] = _summary([refs[i] for i in letters], [hyps[i] for i in letters])
    if groups is not None:
        by = collections.defaultdict(list)
        for i, g in enumerate(groups):
            by[g].append(i)
        report["groups"] = {g: _summary([refs[i] for i in idx], [hyps[i] for i in idx]) for g, idx in sorted(by.items())}
    return report
