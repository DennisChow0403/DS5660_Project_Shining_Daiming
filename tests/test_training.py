import numpy as np
import torch
import torch.nn.functional as F

from fingercoach import ctc, metrics
from fingercoach.data import dataset, preprocess
from fingercoach.models import build_model


def test_edit_distance_and_cer():
    assert metrics.edit_distance("kitten", "sitting") == 3
    assert metrics.edit_distance("", "abc") == 3
    report = metrics.evaluate(["abcd", "ab"], ["abed", "ab"], groups=["x", "y"])
    assert report["overall"]["cer"] == 1 / 6
    assert report["overall"]["cer_mean"] == (1 / 4 + 0) / 2
    assert report["overall"]["exact"] == 0.5
    assert report["groups"]["y"]["cer"] == 0


def test_greedy_decode_merges_repeats_and_drops_blanks():
    tokens = ["<blank>", "a", "b"]
    path = [1, 1, 0, 1, 2, 2, 0, 0]  # a a _ a b b _ _ -> "aab"
    log_probs = F.one_hot(torch.tensor([path]), 3).float().log()
    assert ctc.greedy_decode(log_probs, torch.tensor([8]), tokens) == ["aab"]
    assert ctc.greedy_decode(log_probs, torch.tensor([3]), tokens) == ["a"]


def test_bucket_sampler_covers_every_clip_within_budget():
    lengths = np.random.default_rng(0).integers(20, 300, size=500)
    sampler = dataset.LengthBucketBatchSampler(lengths, max_frames=2000)
    batches = list(sampler)
    assert sorted(i for b in batches for i in b) == list(range(500))
    assert all(max(lengths[b]) * len(b) <= 2000 for b in batches)
    sampler.set_epoch(1)
    assert list(sampler) != batches  # reshuffled


def test_collate_pads_and_concatenates():
    batch = [(torch.ones(5, 3), torch.tensor([1, 2]), 0), (torch.ones(3, 3), torch.tensor([3]), 1)]
    out = dataset.collate(batch)
    assert out["features"].shape == (2, 5, 3) and out["features"][1, 3:].abs().sum() == 0
    assert out["lengths"].tolist() == [5, 3]
    assert out["targets"].tolist() == [1, 2, 3] and out["target_lengths"].tolist() == [2, 1]


def test_conv_model_shapes_and_padding_invariance():
    torch.manual_seed(0)
    model = build_model("conv", preprocess.NUM_FEATURES, 10, dim=32, depth=3).eval()
    a, b = torch.randn(1, 17, preprocess.NUM_FEATURES), torch.randn(1, 30, preprocess.NUM_FEATURES)
    batch = torch.nn.utils.rnn.pad_sequence([a[0], b[0]], batch_first=True)
    log_probs, out_lengths = model(batch, torch.tensor([17, 30]))
    assert log_probs.shape == (2, 15, 10) and out_lengths.tolist() == [9, 15]
    torch.testing.assert_close(log_probs.exp().sum(-1), torch.ones(2, 15))
    alone, _ = model(a, torch.tensor([17]))
    torch.testing.assert_close(log_probs[0, :9], alone[0], atol=1e-5, rtol=1e-5)
