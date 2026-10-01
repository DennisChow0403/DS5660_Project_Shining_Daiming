import numpy as np
import pytest

from fingercoach.data import preprocess


PALM = [0, 5, 9, 17]  # wrist, index / middle / pinky MCP


def fake_hand(n, seed=0, wiggle=0.0, left=False):
    """[n, 21, 3] pixel poses of a palm-out hand, right-hand geometry unless `left`.

    Fingers are random and move by `wiggle` pixels; the palm stays still.
    """
    rng = np.random.default_rng(seed)
    base = rng.uniform(150, 250, size=(21, 3))
    base[:, 2] = 0
    base[PALM, :2] = [[200, 300], [230, 220], [200, 215], [170, 230]]  # index MCP right of pinky MCP
    motion = wiggle * rng.normal(size=(n, 21, 3))
    motion[:, PALM] = 0
    poses = base + motion
    if left:
        poses[..., 0] = 400 - poses[..., 0]
    return poses


def test_resample_keeps_detected_frames_and_skips_gaps():
    frames = np.array([3, 4, 5, 8, 9])
    src, times = preprocess.resample(frames, fps=30, target_fps=30)
    assert src.tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(times, frames / 30)


def test_resample_24_to_30_fps():
    frames = np.arange(48)  # 2 s at 24 fps
    src, times = preprocess.resample(frames, fps=24, target_fps=30)
    assert len(times) == 60  # grid 0, 1/30, ..., 59/30 s covers 0 .. 47/24 s
    np.testing.assert_allclose(np.diff(times), 1 / 30, atol=1e-9)
    assert np.all(np.diff(src) >= 0)


def test_normalize_is_translation_and_scale_invariant():
    poses = fake_hand(20, wiggle=5)
    a = preprocess.normalize_clip({"right": (poses, np.arange(20)), "left": None})
    moved = poses * 2.5 + np.array([400.0, -80.0, 0.0])
    b = preprocess.normalize_clip({"right": (moved, np.arange(20)), "left": None})
    np.testing.assert_allclose(a.landmarks, b.landmarks, atol=1e-5)
    assert b.scale == pytest.approx(2.5 * a.scale)


def test_left_looking_hand_is_mirrored_to_right_geometry():
    frames = np.arange(10)
    right = preprocess.normalize_clip({"right": (fake_hand(10, wiggle=5), frames), "left": None})
    left = preprocess.normalize_clip({"right": None, "left": (fake_hand(10, wiggle=5, left=True), frames)})
    assert not right.mirrored and left.mirrored
    np.testing.assert_allclose(left.landmarks, right.landmarks, atol=1e-5)


def test_hand_shape_overrides_a_wrong_label():
    frames = np.arange(10)
    # a right-looking hand labelled "left", and a left-looking hand labelled "right"
    a = preprocess.normalize_clip({"right": None, "left": (fake_hand(10, wiggle=5), frames)})
    b = preprocess.normalize_clip({"right": (fake_hand(10, wiggle=5, left=True), frames), "left": None})
    assert (a.hand, a.mirrored) == ("left", False)
    assert (b.hand, b.mirrored) == ("right", True)
    np.testing.assert_allclose(a.landmarks, b.landmarks, atol=1e-5)


def test_ambiguous_shape_falls_back_to_label():
    poses = fake_hand(10, wiggle=5)
    poses[:, 5, :2] = [200, 220]  # index and pinky MCP in line with the wrist: palm edge-on
    poses[:, 17, :2] = [200, 240]
    clip = preprocess.normalize_clip({"right": None, "left": (poses, np.arange(10))})
    assert np.isnan(preprocess.left_looking_share(poses))
    assert clip.mirrored
    assert not preprocess.normalize_clip({"right": (poses, np.arange(10)), "left": None}).mirrored


def test_select_hand_prefers_more_frames_then_articulation():
    still, moving = fake_hand(30, seed=1), fake_hand(30, seed=2, wiggle=10)
    assert preprocess.select_hand({"right": (still, np.arange(30)), "left": (moving[:5], np.arange(5))}) == "right"
    assert preprocess.select_hand({"right": (still, np.arange(30)), "left": (moving[:28], np.arange(28))}) == "left"
    assert preprocess.select_hand({"right": None, "left": None}) is None


def test_featurize_shape_and_deltas():
    clip = preprocess.normalize_clip({"right": (fake_hand(12, wiggle=3), np.arange(12)), "left": None})
    feats = preprocess.featurize(clip.landmarks)
    assert feats.shape == (12, preprocess.NUM_FEATURES) and feats.dtype == np.float32
    half = preprocess.NUM_FEATURES // 2
    np.testing.assert_allclose(feats[0, half:], 0)  # first delta is zero
    np.testing.assert_allclose(feats[1:, half:], np.diff(feats[:, :half], axis=0), atol=1e-6)


def test_ctc_length_counts_repeats():
    assert preprocess.ctc_length("abc") == 3
    assert preprocess.ctc_length("hello") == 6
    assert preprocess.ctc_length("aaa") == 5
