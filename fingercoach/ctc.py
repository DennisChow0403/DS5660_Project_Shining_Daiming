"""CTC decoding. Forced alignment and practice-mode scoring will go in fingercoach/scoring/."""
import numpy as np

BLANK = 0


def greedy_decode(log_probs, lengths, tokens):
    """Best path per clip: argmax per frame, merge repeats, drop blanks.

    log_probs [B, T', V] (tensor or array), lengths [B] -> list of B strings.
    """
    best = np.asarray(log_probs.argmax(-1).cpu() if hasattr(log_probs, "cpu") else log_probs.argmax(-1))
    lengths = np.asarray(lengths.cpu() if hasattr(lengths, "cpu") else lengths)
    out = []
    for path, n in zip(best, lengths):
        path = path[:n]
        keep = (path != BLANK) & np.concatenate([[True], path[1:] != path[:-1]])
        out.append("".join(tokens[t] for t in path[keep]))
    return out
