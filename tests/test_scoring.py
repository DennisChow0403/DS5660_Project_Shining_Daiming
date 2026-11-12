import itertools
import string

import numpy as np
import pytest
import torch

from fingercoach.data import preprocess
from fingercoach.models import build_model
from fingercoach.scoring import (LogisticCalibrator, Scorer, check_quality, forced_align, letter_statuses,
                                 letter_windows, log_likelihoods, score, temper)
from fingercoach.scoring import calibration, negatives
from fingercoach.scoring.evaluate import diff_flags

TOKENS = ["<blank>", " "] + list(string.ascii_lowercase)


def collapse(path):
    """CTC collapse: merge repeats, drop blanks."""
    return tuple(t for i, t in enumerate(path) if t != 0 and (i == 0 or t != path[i - 1]))


def brute_force(lp, ids):
    """(log P(ids), best path log prob, best path) by enumerating every path."""
    total, best, best_path = -np.inf, -np.inf, None
    for path in itertools.product(range(lp.shape[1]), repeat=len(lp)):
        if collapse(path) == tuple(ids):
            p = lp[np.arange(len(lp)), path].sum()
            total = np.logaddexp(total, p)
            if p > best:
                best, best_path = p, path
    return total, best, best_path


def random_log_probs(num_steps, vocab, seed):
    x = np.random.default_rng(seed).normal(size=(num_steps, vocab)) * 2
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def peaky(text, frames_per_letter=3, p=0.9):
    """log_probs [T', V] that clearly spell `text`: letter, then blanks, per character."""
    index = {t: i for i, t in enumerate(TOKENS)}
    path = []
    for c in text:
        path += [index[c]] + [0] * (frames_per_letter - 1)
    probs = np.full((len(path), len(TOKENS)), (1 - p) / (len(TOKENS) - 1))
    probs[np.arange(len(path)), path] = p
    return np.log(probs)


@pytest.mark.parametrize("ids", [[1], [1, 2], [2, 2], [1, 2, 1], []])
def test_log_likelihood_and_alignment_match_brute_force(ids):
    lp = random_log_probs(6, 3, seed=len(ids))
    total, best, best_path = brute_force(lp, ids)
    np.testing.assert_allclose(log_likelihoods(lp, [ids])[0], total, rtol=1e-5)
    path_ll, spans = forced_align(lp, ids)
    np.testing.assert_allclose(path_ll, best, rtol=1e-6)
    # every letter's span holds that letter in the brute-force best path
    for k, (a, b) in enumerate(spans if ids else []):
        assert all(best_path[t] == ids[k] for t in range(a, b + 1))


def test_too_short_for_target_is_impossible():
    lp = random_log_probs(2, 3, seed=0)
    assert log_likelihoods(lp, [[1, 1]])[0] == -np.inf  # needs a blank between the repeats
    assert forced_align(lp, [1, 1]) == (-np.inf, None)
    assert score(peaky("ab", 1), "abc", TOKENS)["reason"] == "too_short"


def test_letter_windows_split_blanks_halfway():
    windows = letter_windows(np.array([[1, 1], [6, 7], [8, 8]]))
    assert windows.tolist() == [[1, 4], [4, 8], [8, 9]]


def test_letter_feedback_on_clear_spelling():
    lp = peaky("cut")
    good = score(lp, "cut", TOKENS)
    assert good["decoded"] == "cut" and [x["status"] for x in good["letters"]] == ["ok"] * 3
    assert min(x["conf"] for x in good["letters"]) > 0.9
    assert [x["steps"] for x in good["letters"]] == [[0, 0], [3, 3], [6, 6]]
    wrong = score(lp, "cat", TOKENS)["letters"]
    assert [x["status"] for x in wrong] == ["ok", "wrong", "ok"] and wrong[1]["looks_like"] == "u"
    skipped = score(lp, "cust", TOKENS)["letters"]
    assert [x["status"] in ("wrong", "missing") for x in skipped] == [False, False, True, False]
    assert skipped[2]["status"] == "missing"
    # any of the three l's may be the extra one; spillover suppression keeps one flag
    double = [x["status"] for x in score(peaky("hello"), "helllo", TOKENS)["letters"]]
    flagged = [i for i, x in enumerate(double) if x in ("wrong", "missing")]
    assert len(flagged) == 1 and flagged[0] in (2, 3, 4) and double[flagged[0]] == "missing"
    spaced = score(peaky("ab c"), "ab c", TOKENS)["letters"]
    assert spaced[2]["conf"] is None and [x["status"] for x in spaced] == ["ok"] * 4
    assert good["features"]["ll_per_char"] > score(lp, "cat", TOKENS)["features"]["ll_per_char"]


def test_letter_statuses_thresholds_and_spillover():
    def letter(conf, sub=1.0, dele=2.0):
        return dict(conf=conf, sub_margin=sub, del_margin=dele, looks_like="x")
    letters = [letter(0.9), letter(0.6), letter(0.1), letter(0.05, dele=-1.0), letter(0.3), letter(None), letter(0.2)]
    assert letter_statuses(letters, 0.5, 0.8, suppress_spillover=False) == [
        "ok", "unclear", "wrong", "missing", "wrong", "ok", "wrong"]
    assert letter_statuses(letters, 0.5, 0.8) == ["ok", "unclear", "unclear", "missing", "unclear", "ok", "wrong"]
    assert letter_statuses(letters, 0.08, 0.8)[2:5] == ["unclear", "missing", "unclear"]


def test_temperature_softens_without_changing_the_transcript():
    lp = random_log_probs(8, 4, seed=3)
    soft = temper(lp, 2.0)
    np.testing.assert_allclose(np.exp(soft).sum(1), 1, rtol=1e-5)
    assert (soft.argmax(1) == lp.argmax(1)).all() and soft.max() < lp.max()
    np.testing.assert_array_equal(temper(lp, 1.0), lp.astype(np.float32))
    cal = LogisticCalibrator(("ll_per_char", "min_log_conf"), [1.0, 1.0], 0.0, [0, 0], [1, 1], dict(temperature=2.0))
    lp = peaky("cut")
    from_calibrator = score(lp, "cat", TOKENS, calibrator=cal)["letters"][1]["conf"]
    assert from_calibrator == score(lp, "cat", TOKENS, temperature=2.0)["letters"][1]["conf"]
    assert from_calibrator > score(lp, "cat", TOKENS)["letters"][1]["conf"]


def test_score_uses_step_times_and_calibrator():
    lp = peaky("cut")
    times = np.arange(len(lp)) / 15.0
    cal = LogisticCalibrator(("ll_per_char", "min_log_conf"), [1.0, 1.0], 0.0, [0, 0], [1, 1])
    out = score(lp, "cut", TOKENS, step_times=times, calibrator=cal)
    assert 0 <= out["score"] <= 100
    letters = out["letters"]
    assert letters[0]["t_start"] == 0 and letters[-1]["t_end"] == pytest.approx(7 / 15)
    assert all(a["t_end"] == b["t_start"] for a, b in zip(letters, letters[1:]))


def test_scorer_matches_unbatched_model():
    torch.manual_seed(0)
    model = build_model("conv", preprocess.NUM_FEATURES, len(TOKENS), dim=32, depth=3).eval()
    rng = np.random.default_rng(0)
    clips = [rng.normal(size=(n, 21, 2)).astype(np.float32) for n in (40, 25, 61)]
    scorer = Scorer(model, TOKENS)
    batched = scorer.log_probs(clips, max_frames=100)
    for clip, lp in zip(clips, batched):
        alone = scorer.log_probs([clip])[0]
        assert lp.shape == (-(-len(clip) // 2), len(TOKENS))
        np.testing.assert_allclose(lp, alone, atol=1e-5)
    out = scorer(clips[0], np.arange(40) / 30.0, "ab")
    assert out["ok"] and len(out["letters"]) == 2 and out["score"] is None


def test_quality_gate():
    assert check_quality(100, 0, "cat") == "no_hand"
    assert check_quality(100, 30, "cat") == "hand_not_visible"
    assert check_quality(10, 5, "abcd", stride=2) == "too_short"
    assert check_quality(100, 90, "cat", stride=2) is None


@pytest.mark.parametrize("kind", negatives.KINDS)
def test_negatives_ground_truth(kind):
    rng = np.random.default_rng(0)
    for label in ["hello world", "anna", "marion brown", "ab"]:
        for _ in range(50):
            a = negatives.perturb(label, kind, rng)
            if a is None:
                continue
            assert a.target != label and a.kind == kind
            if kind in ("substitute", "confusable"):
                (i,) = a.errors
                assert a.target[:i] + a.looks_like[i] + a.target[i + 1:] == label
                if kind == "confusable":
                    assert a.target[i] in negatives.LOOKALIKES[label[i]]
            elif kind == "skip":
                assert a.errors and all(a.target[:k] + a.target[k + 1:] == label for k in a.errors)
            elif kind == "extra":
                assert a.errors == () and len(a.target) == len(label) - 1 and "  " not in f" {a.target} "
            else:
                i, j = a.errors
                assert j == i + 1 and a.target[i] == label[j] and a.target[j] == label[i]


def test_diff_flags_baseline():
    assert diff_flags("cat", "cat") == set()
    assert diff_flags("cat", "cut") == {1}
    assert diff_flags("cat", "ct") == {1}
    assert diff_flags("cat", "cart") == set()


def test_metrics():
    y = np.array([0, 0, 1, 1])
    assert calibration.auroc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert calibration.auroc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert calibration.auroc(y, [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert calibration.average_precision(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert calibration.equal_error_rate(y, [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert calibration.expected_calibration_error([0.05, 0.95], [0, 1]) == pytest.approx(0.05)
    assert calibration.precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0]) == dict(precision=0.5, recall=0.5, f1=0.5)


def test_calibrator_fit_and_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    rows = [dict(ll_per_char=v, min_log_conf=v / 2) for v in np.r_[rng.normal(-0.5, 0.3, 200), rng.normal(-3, 1, 200)]]
    correct = np.r_[np.ones(200), np.zeros(200)]
    cal = LogisticCalibrator.fit(rows, correct)
    p = cal.prob(rows)
    assert p[:200].mean() > 0.8 and p[200:].mean() < 0.2
    assert cal.prob(dict(ll_per_char=-0.2, min_log_conf=-0.1)) > cal.prob(dict(ll_per_char=-4, min_log_conf=-2))
    cal.save(tmp_path / "cal.json")
    np.testing.assert_allclose(LogisticCalibrator.load(tmp_path / "cal.json").prob(rows), p)
