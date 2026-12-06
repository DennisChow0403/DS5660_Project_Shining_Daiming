import string

import numpy as np
import torch

from fingercoach.data import preprocess
from fingercoach.data.augment import stretch
from fingercoach.models import build_model
from fingercoach.robustness import change_fps, conditions, evaluate_condition
from fingercoach.scoring import LogisticCalibrator, Scorer
from fingercoach.scoring.calibration import FEATURES

TOKENS = ["<blank>", " "] + list(string.ascii_lowercase)


def clip(n=90, gap=(40, 50), seed=0):
    rng = np.random.default_rng(seed)
    times = np.arange(n, dtype=np.float32) / 30
    keep = np.ones(n, bool)
    keep[gap[0]:gap[1]] = False  # a detection gap, as stored in the processed splits
    return rng.normal(size=(n, 21, 2)).astype(np.float32)[keep], times[keep]


def test_fps_30_is_the_identity():
    x, t = clip()
    y, u = change_fps(x, t, 30)
    np.testing.assert_array_equal(y, x)
    np.testing.assert_allclose(u, t, atol=1e-5)


def test_fps_15_keeps_every_other_frame_and_the_gaps():
    x, t = clip()
    y, u = change_fps(x, t, 15)
    seen = {tuple(f.ravel()[:4]) for f in y}
    assert seen == {tuple(f.ravel()[:4]) for f in x[::2]}  # the camera sees every other source frame
    assert abs(len(y) - len(x)) <= 2  # each one is shown twice on the server's 30 fps grid
    assert np.diff(u).max() > 0.3  # the 10-frame detection gap stays a gap


def test_speed_conditions_change_the_length():
    x, t = clip(gap=(0, 0))
    assert len(stretch(x, t, 0.5)[0]) == 2 * len(x) - 1
    assert len(stretch(x, t, 1.5)[0]) == int(np.ceil((len(x) - 1) / 1.5)) + 1
    names = list(conditions())
    assert names[0] == "original" and "speed 0.5x" in names and "15 fps" in names


def test_evaluate_condition_runs_end_to_end():
    torch.manual_seed(0)
    model = build_model("conv", preprocess.NUM_FEATURES, len(TOKENS), dim=32, depth=3).eval()
    scorer = Scorer(model, TOKENS)
    calibrator = LogisticCalibrator(FEATURES, [1.0, 1.0], 0.0, [0.0, 0.0], [1.0, 1.0],
                                    info=dict(temperature=1.5, flag_below=0.01))
    clips = []
    for i, (label, signer) in enumerate([("maria", "s1"), ("cat", "s1"), ("james", "s2"), ("dog", "s3")]):
        x, t = clip(n=60, gap=(0, 0), seed=i)
        clips.append(dict(landmarks=x, times=t, label=label, signer=signer))
    out = evaluate_condition(scorer, calibrator, clips, list(range(4)), seed=0, rounds=50)
    assert 0 <= out["recognition"]["cer"] and len(out["recognition"]["cer_ci95"]) == 2
    s = out["scoring"]
    assert 0 <= s["word_auroc"] <= 1 and 0 <= s["mean_score_correct"] <= 100
    assert evaluate_condition(scorer, None, clips, list(range(4)), seed=0, rounds=50).keys() == {"recognition"}
