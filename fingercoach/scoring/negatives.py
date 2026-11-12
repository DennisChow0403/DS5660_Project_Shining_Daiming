"""Synthetic wrong attempts for evaluating practice-mode scoring.

FSboard has no recordings of wrong attempts, so a real clip of someone signing
`label` is scored against a perturbed target: as if the learner had been asked
for the target and made one mistake.

    substitute   a target letter signed as another letter      target = label with label[i] -> c
    confusable   the same with a look-alike letter (LOOKALIKES)
    skip         a target letter left out                      target = label with a letter inserted
    extra        a letter signed that is not in the target     target = label without label[i]
    swap         two neighboring letters signed in reverse     target = label with i, i+1 exchanged

`errors` holds the target positions a perfect scorer would flag (several for a
skip next to the same letter, since either copy may be the missing one; none
for `extra`, which has no wrong target letter). `looks_like` maps a flagged
position to the letter actually signed there.
"""
import dataclasses
import string

LETTERS = string.ascii_lowercase
KINDS = ("substitute", "confusable", "skip", "extra", "swap")
# Commonly confused fingerspelled letters (not exhaustive): closed-fist letters
# (A/S/T, M/N), two-finger letters (U/V, R/U), letters that differ mainly in
# orientation (H/U, K/P, G/Q, G/H) or motion (I/J), and the C/O curve.
LOOKALIKE_PAIRS = ("as", "at", "st", "mn", "uv", "ru", "hu", "kp", "gq", "gh", "ij", "co")
LOOKALIKES = {}
for _a, _b in LOOKALIKE_PAIRS:
    LOOKALIKES.setdefault(_a, []).append(_b)
    LOOKALIKES.setdefault(_b, []).append(_a)


@dataclasses.dataclass
class Attempt:
    kind: str  # "correct" or one of KINDS
    target: str
    errors: tuple = ()
    looks_like: dict = dataclasses.field(default_factory=dict)


def _in_word(label, i):
    """Whether letter i has a letter neighbor (so removing it leaves the word non-empty)."""
    return (i > 0 and label[i - 1] in LETTERS) or (i + 1 < len(label) and label[i + 1] in LETTERS)


def perturb(label, kind, rng):
    """One wrong attempt of `kind` for a clip signing `label`, or None if the kind does not apply."""
    letters = [i for i, c in enumerate(label) if c in LETTERS]
    if kind in ("substitute", "confusable"):
        pool = letters if kind == "substitute" else [i for i in letters if label[i] in LOOKALIKES]
        if not pool:
            return None
        i = int(rng.choice(pool))
        options = [c for c in LETTERS if c != label[i]] if kind == "substitute" else LOOKALIKES[label[i]]
        c = str(rng.choice(options))
        return Attempt(kind, label[:i] + c + label[i + 1:], (i,), {i: label[i]})
    if kind == "skip":
        if not letters:
            return None
        j = int(rng.choice(letters)) + int(rng.integers(2))  # insert before or after a letter
        target = label[:j] + str(rng.choice(list(LETTERS))) + label[j:]
        return Attempt(kind, target, tuple(k for k in range(len(target)) if target[:k] + target[k + 1:] == label))
    if kind == "extra":
        pool = [i for i in letters if _in_word(label, i)]
        if not pool:
            return None
        i = int(rng.choice(pool))
        return Attempt(kind, label[:i] + label[i + 1:])
    if kind == "swap":
        pool = [i for i in letters if i + 1 < len(label) and label[i + 1] in LETTERS and label[i + 1] != label[i]]
        if not pool:
            return None
        i = int(rng.choice(pool))
        return Attempt(kind, label[:i] + label[i + 1] + label[i] + label[i + 2:], (i, i + 1),
                       {i: label[i], i + 1: label[i + 1]})
    raise ValueError(f"unknown kind {kind!r}")
