"""Augmentation invariants and integration with the CTC data pipeline."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from fingercoach.data import augment, dataset, preprocess
from fingercoach.models import build_model


def sample(n=60):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(n, 21, 2)).astype(np.float32)
    return x, np.arange(n, dtype=np.float32) / 30


@pytest.mark.parametrize("mode", augment.MODES)
def test_modes_reproducible_finite_and_do_not_modify_inputs(mode):
    x, t = sample()
    before = x.copy(), t.copy()
    aug = augment.Augmenter(mode, spatial_probability=1, temporal_probability=1)
    a, at = aug(x, t, np.random.default_rng(4))
    b, bt = aug(x, t, np.random.default_rng(4))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(at, bt)
    np.testing.assert_array_equal(x, before[0])
    np.testing.assert_array_equal(t, before[1])
    assert a.dtype == at.dtype == np.float32
    assert a.shape == (len(at), 21, 2) and np.isfinite(a).all()
    assert np.isfinite(at).all() and np.all(np.diff(at) > 0)
    assert len(a) <= aug.max_lengths([len(x)])[0]
    if mode == "none":
        np.testing.assert_array_equal(a, x)
    else:
        assert a.shape != x.shape or not np.array_equal(a, x)


def test_spatial_affine_preserves_shape_and_handedness_without_jitter():
    x, t = sample()
    x[:] = x[0]  # same geometry in every frame
    aug = augment.Augmenter("spatial", spatial_probability=1, jitter_std=0,
                            scale_min=1.05, scale_max=1.05)
    y, yt = aug(x, t, np.random.default_rng(2))
    np.testing.assert_array_equal(yt, t)
    np.testing.assert_allclose(y, np.broadcast_to(y[0], y.shape))
    np.testing.assert_allclose(np.linalg.norm(y[:, 1:] - y[:, :1], axis=-1),
                               1.05 * np.linalg.norm(x[:, 1:] - x[:, :1], axis=-1), rtol=1e-5)
    def orientation(a):
        u, v = a[:, 5] - a[:, 0], a[:, 17] - a[:, 0]
        return np.sign(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    np.testing.assert_array_equal(orientation(x), orientation(y))


@pytest.mark.parametrize("speed", [0.8, 1.2])
def test_temporal_changes_model_features_and_duration(speed):
    x, t = sample()
    aug = augment.Augmenter("temporal", temporal_probability=1,
                            speed_min=speed, speed_max=speed, drop_max=0)
    y, yt = aug(x, t, np.random.default_rng(0))
    assert (len(y) > len(x)) if speed < 1 else (len(y) < len(x))
    assert yt[-1] - yt[0] == pytest.approx((t[-1] - t[0]) / speed)
    assert preprocess.featurize(y).shape != preprocess.featurize(x).shape
    np.testing.assert_array_equal(y[[0, -1]], x[[0, -1]])


def test_temporal_does_not_interpolate_across_missing_detection_gap():
    x = np.zeros((10, 21, 2), np.float32)
    x[5:] = 100
    t = np.r_[np.arange(5) / 30, 2 + np.arange(5) / 30].astype(np.float32)
    aug = augment.Augmenter("temporal", temporal_probability=1,
                            speed_min=0.8, speed_max=0.8, drop_max=0)
    y, yt = aug(x, t, np.random.default_rng(0))
    assert np.all((y == 0) | (y == 100))
    assert not np.any((yt > t[4] / .8 + 1e-6) & (yt < t[5] / .8 - 1e-6))


def test_drop_frames_keeps_endpoints_and_matching_timestamps():
    x, t = sample(200)
    aug = augment.Augmenter("temporal", temporal_probability=1,
                            speed_min=1, speed_max=1, drop_max=.5)
    y, yt = aug(x, t, np.random.default_rng(8))
    assert 2 <= len(y) < len(x)
    indices = np.rint(yt * 30).astype(int)
    np.testing.assert_array_equal(y, x[indices])
    np.testing.assert_array_equal(indices[[0, -1]], [0, len(x) - 1])


class Split:
    def __init__(self, lengths=(60, 70, 80), label="ab"):
        self.offsets = np.r_[0, np.cumsum(lengths)]
        self.data = {"labels": np.array([label] * len(lengths))}
        self.clips = [dict(landmarks=sample(n)[0], times=sample(n)[1], label=label) for n in lengths]

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        return self.clips[i]


def test_ctc_repeat_guard_falls_back_and_rejects_bad_original():
    # 'aa' requires 3 output frames; 5 input frames at stride 2 just suffice.
    split = Split((5,), "aa")
    aug = augment.Augmenter("temporal", temporal_probability=1,
                            speed_min=2, speed_max=2, drop_max=0)
    ds = dataset.CTCDataset(split, ["<blank>", "a"], augment=aug, ctc_stride=2)
    np.testing.assert_array_equal(ds[0][0].numpy(), preprocess.featurize(split[0]["landmarks"]))
    with pytest.raises(ValueError, match="too short for CTC"):
        dataset.CTCDataset(Split((4,), "aa"), ["<blank>", "a"], augment=aug, ctc_stride=2)


def test_epoch_randomness_validation_and_actual_batch_budget():
    split = Split()
    aug = augment.Augmenter("combined", spatial_probability=1, temporal_probability=1)
    ds = dataset.CTCDataset(split, ["<blank>", "a", "b"], augment=aug, seed=7, ctc_stride=2)
    before = ds[0][0].numpy()
    ds.set_epoch(2)
    after = ds[0][0].numpy()
    assert before.shape != after.shape or not np.array_equal(before, after)
    sampler = dataset.LengthBucketBatchSampler(ds.batch_lengths, max_frames=180)
    for epoch in range(10):
        ds.set_epoch(epoch)
        for batch in sampler:
            assert max(len(ds[i][0]) for i in batch) * len(batch) <= 180
    val = dataset.CTCDataset(split, ["<blank>", "a", "b"])
    val.set_epoch(10)
    np.testing.assert_array_equal(val[0][0].numpy(), preprocess.featurize(split[0]["landmarks"]))
    # Worker processes must use exactly the same per-sample RNG.
    single = list(torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=dataset.collate, num_workers=0))
    multi = list(torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=dataset.collate, num_workers=2))
    for a, b in zip(single, multi):
        torch.testing.assert_close(a["features"], b["features"])


def test_oversized_clip_is_reported_instead_of_exceeding_budget():
    with pytest.raises(ValueError, match="longest clip"):
        dataset.LengthBucketBatchSampler([101], max_frames=100)


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_model_declared_ctc_stride_matches_output(stride):
    model = build_model("conv", 84, 3, dim=8, depth=2, stride=stride).eval()
    _, lengths = model(torch.randn(2, 17, 84), torch.tensor([17, 12]))
    assert lengths.tolist() == [(n + model.ctc_stride - 1) // model.ctc_stride for n in [17, 12]]


def test_single_frame_and_invalid_parameters():
    x, t = sample(1)
    y, yt = augment.Augmenter("temporal")(x, t, np.random.default_rng(0))
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(t, yt)
    with pytest.raises(ValueError):
        replace(augment.Augmenter(), speed_min=0)
