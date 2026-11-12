import numpy as np

from fingercoach.evaluate import bootstrap_cer, interval


def test_signer_bootstrap():
    dist = np.array([[1.0, 0.0, 2.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    length = np.array([10.0, 10.0, 10.0, 10.0])
    one_signer = bootstrap_cer(dist, length, np.array(["a"] * 4), rounds=50, seed=0)
    np.testing.assert_allclose(one_signer, np.tile([0.1, 0.05], (50, 1)))
    two = bootstrap_cer(dist, length, np.array(["a", "a", "b", "b"]), rounds=2000, seed=0)
    assert two.shape == (2000, 2)
    # every resample is a mix of signer a (CER 0.05 / 0.0) and signer b (0.15 / 0.1)
    assert two[:, 0].min() >= 0.05 - 1e-12 and two[:, 0].max() <= 0.15 + 1e-12
    np.testing.assert_allclose(two[:, 0] - two[:, 1], 0.05)  # paired: model 1 is 0.05 better on every signer
    lo, hi = interval(two[:, 0])
    assert lo < 0.1 < hi
