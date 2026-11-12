"""CTC forced alignment (Viterbi): where in time each target letter was signed."""
import numpy as np

from ..ctc import BLANK


def forced_align(log_probs, ids, blank=BLANK):
    """Most likely CTC path of the token ids `ids` through log_probs [T', V].

    Returns (log probability of that path, spans [L, 2] holding the first and
    last output step aligned to each letter), or (-inf, None) if T' is too
    short for `ids`.
    """
    lp = np.asarray(log_probs, np.float64)
    num_steps, num_letters = len(lp), len(ids)
    ext = np.full(2 * num_letters + 1, blank, np.int64)  # blank, y1, blank, y2, ..., yL, blank
    ext[1::2] = ids
    num_states = len(ext)
    emit = lp[:, ext]
    # A letter may follow the previous letter directly unless the two are equal.
    can_skip = np.zeros(num_states, bool)
    can_skip[3::2] = ext[3::2] != ext[1:-2:2]
    delta = np.full(num_states, -np.inf)
    delta[:2] = emit[0, :2]
    back = np.zeros((num_steps, num_states), np.int64)  # 0: stay, 1: from s-1, 2: from s-2
    cand = np.empty((3, num_states))
    for t in range(1, num_steps):
        cand.fill(-np.inf)
        cand[0] = delta
        cand[1, 1:] = delta[:-1]
        cand[2, 2:] = np.where(can_skip[2:], delta[:-2], -np.inf)
        back[t] = cand.argmax(0)
        delta = cand[back[t], np.arange(num_states)] + emit[t]
    ends = [num_states - 1] + ([num_states - 2] if num_states > 1 else [])
    state = max(ends, key=lambda s: delta[s])
    best = float(delta[state])
    if not np.isfinite(best):
        return -np.inf, None
    states = np.empty(num_steps, np.int64)
    for t in range(num_steps - 1, -1, -1):
        states[t] = state
        state -= back[t, state]
    spans = np.zeros((num_letters, 2), np.int64)
    for k in range(num_letters):
        steps = np.flatnonzero(states == 2 * k + 1)
        spans[k] = steps[0], steps[-1]
    return best, spans


def letter_windows(spans):
    """Replay window [start, end) in output steps for each aligned letter.

    CTC outputs are peaky (a letter usually holds 1-2 steps, blanks fill the
    rest), so the blank steps between two letters are split halfway. The first
    window starts at its letter's first step; the last ends after its letter's
    last step.
    """
    spans = np.asarray(spans)
    starts = np.empty(len(spans), np.int64)
    ends = np.empty(len(spans), np.int64)
    starts[0], ends[-1] = spans[0, 0], spans[-1, 1] + 1
    boundaries = (spans[:-1, 1] + spans[1:, 0] + 2) // 2
    starts[1:], ends[:-1] = boundaries, boundaries
    return np.stack([starts, ends], axis=1)
