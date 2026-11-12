"""Practice-mode scores from a CTC recognizer: word score, per-letter feedback, letter timing.

Every score is a likelihood test on the recognizer's output log_probs [T', V]
(log-softmax, blank = 0) for one attempt, the same idea as Goodness of
Pronunciation scoring in speech:

- Word: log P(target | x) per character, plus the worst letter confidence,
  mapped to 0-100 by a calibrator fitted on validation signers
  (`calibration.LogisticCalibrator`).
- Letter i: the target competes with every one-letter substitution
  target[i -> c] (c of the same kind: letter for letter, digit for digit) and
  with the target minus letter i:
      conf_i = P(target) / (P(target) + sum_c P(target[i -> c]) + P(target without i))
      sub_margin_i = log P(target) - max_c log P(target[i -> c])   (< 0: "looked like c")
      del_margin_i = log P(target) - log P(target without i)        (< 0: letter skipped)
  A letter with conf below `flag_below` is flagged: "missing" if the deletion is
  its strongest competitor, otherwise "wrong" (looks_like = best substitute).
  One real mistake also lowers its neighbors' tests (any hypothesis that moves
  the alignment can beat a wrong target), so in a run of adjacent flagged
  letters only the least confident stays flagged and the rest become "unclear".
  Spaces and punctuation are not handshapes and are not tested.
- Timing: Viterbi forced alignment gives each letter's output steps, and a
  replay window in seconds.

Before any test, the log-probabilities can be temperature-scaled,
log_softmax(log_probs / T). CTC models trained to low loss are overconfident
(validation loss rises while CER still falls), which pushes a misread
target's probability toward zero; `evaluate` fits T on validation signers.
"""
import math
import string

import numpy as np
import torch
import torch.nn.functional as F

from ..ctc import BLANK, greedy_decode
from ..data import preprocess
from .align import forced_align, letter_windows

LETTERS = frozenset(string.ascii_lowercase)
DIGITS = frozenset(string.digits)
# Default letter thresholds on conf; `evaluate` tunes flag_below on validation
# signers and stores it in calibration.json.
FLAG_BELOW = 0.5
UNCLEAR_BELOW = 0.8
FLAGGED = ("wrong", "missing")
# Word features are floored so that impossible targets (log P = -inf) stay usable.
FEATURE_FLOOR = -30.0
# Quality gate: ask to record again if the hand was seen in fewer frames than this share.
MIN_HAND_SHARE = 0.5


def _numpy(log_probs):
    if torch.is_tensor(log_probs):
        log_probs = log_probs.detach().float().cpu().numpy()
    return np.asarray(log_probs, np.float32)


def temper(log_probs, temperature=1.0):
    """log_softmax(log_probs / T) per output step. T > 1 softens an overconfident model;
    the most likely token at each step, and so the greedy transcript, does not change."""
    lp = _numpy(log_probs)
    if temperature == 1:
        return lp
    x = lp / temperature
    return (x - np.logaddexp.reduce(x, axis=1, keepdims=True)).astype(np.float32)


def log_likelihoods(log_probs, targets):
    """log P(target | x) for each target (a list of token ids) under one clip's log_probs [T', V].

    -inf where the clip has too few output steps for a target.
    """
    if not targets:
        return np.zeros(0)
    lp = torch.from_numpy(_numpy(log_probs))
    num_steps, n = lp.shape[0], len(targets)
    lengths = torch.tensor([len(t) for t in targets])
    padded = torch.zeros(n, max(1, int(lengths.max())), dtype=torch.long)
    for i, t in enumerate(targets):
        padded[i, :len(t)] = torch.as_tensor(t, dtype=torch.long)
    nll = F.ctc_loss(lp[:, None].expand(num_steps, n, lp.shape[1]), padded, torch.full((n,), num_steps), lengths,
                     blank=BLANK, reduction="none", zero_infinity=False)
    return -nll.double().numpy()


def substitutes(char, tokens):
    """Characters tested as substitutions for `char`: same kind (letter or digit); none for space or punctuation."""
    for kind in (LETTERS, DIGITS):
        if char in kind:
            return [c for c in tokens if c in kind and c != char]
    return []


def letter_tests(log_probs, target, tokens):
    """Likelihood tests for every target position.

    Returns (log P(target | x), one dict per character with conf, sub_margin,
    looks_like (best substitute) and del_margin). All four are None for
    characters that are not tested (space, punctuation).
    """
    index = {t: i for i, t in enumerate(tokens)}
    ids = [index[c] for c in target]
    hyps, where = [ids], []
    for i, char in enumerate(target):
        subs = substitutes(char, tokens)
        where.append((len(hyps), subs))
        if subs:
            hyps += [ids[:i] + [index[c]] + ids[i + 1:] for c in subs]
            hyps.append(ids[:i] + ids[i + 1:])
    ll = log_likelihoods(log_probs, hyps)
    target_ll = float(ll[0])
    letters = []
    for char, (start, subs) in zip(target, where):
        if not subs:
            letters.append(dict(char=char, conf=None, sub_margin=None, looks_like=None, del_margin=None))
            continue
        sub_ll, del_ll = ll[start:start + len(subs)], ll[start + len(subs)]
        total = np.logaddexp.reduce(np.concatenate([[target_ll, del_ll], sub_ll]))
        best = int(np.argmax(sub_ll))
        letters.append(dict(char=char, conf=float(np.exp(target_ll - total)), sub_margin=float(target_ll - sub_ll[best]),
                            looks_like=subs[best], del_margin=float(target_ll - del_ll)))
    return target_ll, letters


def letter_statuses(letters, flag_below=FLAG_BELOW, unclear_below=UNCLEAR_BELOW, suppress_spillover=True):
    """"ok", "unclear", "wrong" or "missing" for each dict from `letter_tests` (see the module docstring)."""
    status = []
    for x in letters:
        if x["conf"] is None or x["conf"] >= unclear_below:
            status.append("ok")
        elif x["conf"] >= flag_below:
            status.append("unclear")
        else:
            status.append("missing" if x["del_margin"] < x["sub_margin"] else "wrong")
    if suppress_spillover:
        i = 0
        while i < len(status):
            j = i
            while j < len(status) and status[j] in FLAGGED:
                j += 1
            if j - i > 1:
                keep = min(range(i, j), key=lambda k: letters[k]["conf"])
                for k in range(i, j):
                    if k != keep:
                        status[k] = "unclear"
            i = j + 1
    return status


def word_features(target_ll, letters, target):
    """Inputs of the word-score calibrator."""
    confs = [x["conf"] for x in letters if x["conf"] is not None]
    worst = min(confs, default=1.0)
    return dict(ll_per_char=max(FEATURE_FLOOR, target_ll / len(target)),
                min_log_conf=max(FEATURE_FLOOR, math.log(worst) if worst > 0 else -math.inf))


def check_quality(num_frames, num_hand_frames, target, stride=1, min_hand_share=MIN_HAND_SHARE):
    """Reason to ask the learner to record again ("no_hand", "hand_not_visible", "too_short"), or None."""
    if num_hand_frames == 0:
        return "no_hand"
    if num_hand_frames < min_hand_share * num_frames:
        return "hand_not_visible"
    if -(-num_hand_frames // stride) < preprocess.ctc_length(target):
        return "too_short"
    return None


def score(log_probs, target, tokens, step_times=None, calibrator=None, flag_below=None, unclear_below=UNCLEAR_BELOW,
          temperature=None):
    """Score one attempt at `target` from the recognizer's log_probs [T', V].

    step_times [T'] is the time in seconds of each output step (for a model with
    stride s, the clip's times[::s]); without it, letter windows are in steps.
    flag_below and temperature default to the calibrator's tuned values, else
    FLAG_BELOW and 1.
    Returns a JSON-serializable dict: score (0-100, None without a calibrator),
    features, decoded (greedy transcript), and per character: char, conf, status,
    looks_like, sub_margin, del_margin, steps (aligned output steps), t_start,
    t_end (replay window). ok is False, with a reason, if the clip is too short.
    """
    info = calibrator.info if calibrator is not None else {}
    flag_below = info.get("flag_below", FLAG_BELOW) if flag_below is None else flag_below
    temperature = info.get("temperature", 1.0) if temperature is None else temperature
    lp = temper(log_probs, temperature)
    num_steps = len(lp)
    unknown = set(target) - set(tokens[1:])
    if not target or unknown:
        raise ValueError(f"target must be non-empty and use vocabulary characters, got {target!r}")
    out = dict(target=target, decoded=greedy_decode(lp[None], np.array([num_steps]), tokens)[0], num_steps=num_steps)
    if num_steps < preprocess.ctc_length(target):
        return dict(out, ok=False, reason="too_short", score=None, features=None, letters=[])
    target_ll, letters = letter_tests(lp, target, tokens)
    index = {t: i for i, t in enumerate(tokens)}
    _, spans = forced_align(lp, [index[c] for c in target])
    windows = letter_windows(spans)
    if step_times is None:
        step_times = np.arange(num_steps, dtype=np.float64)
    step_times = np.asarray(step_times, np.float64)
    step = float(np.median(np.diff(step_times))) if num_steps > 1 else 0.0
    edge_times = np.append(step_times, step_times[-1] + step)
    statuses = letter_statuses(letters, flag_below, unclear_below)
    for letter, status, span, (start, end) in zip(letters, statuses, spans, windows):
        letter.update(status=status, steps=[int(span[0]), int(span[1])],
                      t_start=float(edge_times[start]), t_end=float(edge_times[end]))
    features = word_features(target_ll, letters, target)
    return dict(out, ok=True, reason=None, log_likelihood=target_ll, features=features,
                score=calibrator.score(features) if calibrator is not None else None, letters=letters)


class Scorer:
    """Stage-1 landmarks -> scores with a trained recognizer (server and offline evaluation)."""

    def __init__(self, model, tokens, calibrator=None, flag_below=None, unclear_below=UNCLEAR_BELOW, device="cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokens = tokens
        self.calibrator = calibrator
        self.flag_below = flag_below
        self.unclear_below = unclear_below
        self.stride = getattr(model, "ctc_stride", 1)

    @classmethod
    def from_checkpoint(cls, checkpoint, calibration=None, **kwargs):
        from ..models import load_model
        from .calibration import LogisticCalibrator
        model, tokens, _ = load_model(checkpoint)
        return cls(model, tokens, LogisticCalibrator.load(calibration) if calibration else None, **kwargs)

    @torch.no_grad()
    def log_probs(self, landmarks_list, max_frames=30000):
        """Stage-1 landmarks [T, 21, 2] per clip -> list of log_probs [T', V] arrays (batched by length)."""
        features = [torch.from_numpy(preprocess.featurize(x)) for x in landmarks_list]
        out = [None] * len(features)
        batch = []

        def flush():
            lengths = torch.tensor([len(features[i]) for i in batch])
            x = torch.nn.utils.rnn.pad_sequence([features[i] for i in batch], batch_first=True)
            lp, out_lengths = self.model(x.to(self.device), lengths.to(self.device))
            for j, i in enumerate(batch):
                out[i] = lp[j, :out_lengths[j]].float().cpu().numpy()
            batch.clear()

        for i in np.argsort([len(f) for f in features], kind="stable"):
            if batch and len(features[i]) * (len(batch) + 1) > max_frames:
                flush()
            batch.append(int(i))
        if batch:
            flush()
        return out

    def __call__(self, landmarks, times, target):
        lp = self.log_probs([landmarks])[0]
        step_times = np.asarray(times, np.float64)[::self.stride][:len(lp)]
        return score(lp, target, self.tokens, step_times, self.calibrator, self.flag_below, self.unclear_below)
