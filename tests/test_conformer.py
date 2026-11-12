import torch
import torch.nn.functional as F

from fingercoach.data import preprocess
from fingercoach.models import build_model, load_model
from fingercoach.models.conformer import rotary_tables, rotate

SMALL = dict(dim=32, conv_depth=2, depth=2, heads=4, ff_mult=2)


def test_shapes_and_padding_invariance():
    torch.manual_seed(0)
    model = build_model("conformer", preprocess.NUM_FEATURES, 10, **SMALL).eval()
    a, b = torch.randn(1, 17, preprocess.NUM_FEATURES), torch.randn(1, 30, preprocess.NUM_FEATURES)
    batch = torch.nn.utils.rnn.pad_sequence([a[0], b[0]], batch_first=True)
    log_probs, out_lengths = model(batch, torch.tensor([17, 30]))
    assert log_probs.shape == (2, 15, 10) and out_lengths.tolist() == [9, 15]
    torch.testing.assert_close(log_probs.exp().sum(-1), torch.ones(2, 15))
    alone, _ = model(a, torch.tensor([17]))
    torch.testing.assert_close(log_probs[0, :9], alone[0], atol=1e-5, rtol=1e-5)


def test_default_size_and_stride_contract():
    model = build_model("conformer", preprocess.NUM_FEATURES, 60)
    assert 3.0e6 < sum(p.numel() for p in model.parameters()) < 3.3e6
    assert model.ctc_stride == 2
    _, out_lengths = model.eval()(torch.randn(3, 21, preprocess.NUM_FEATURES), torch.tensor([21, 20, 1]))
    assert out_lengths.tolist() == [11, 10, 1]


def test_rotary_scores_depend_only_on_distance():
    torch.manual_seed(0)
    cos, sin = rotary_tables(20, 8, "cpu")
    q, k = torch.randn(8), torch.randn(8)

    def score(i, j):
        qi = rotate(q.expand(1, 1, 20, 8), cos, sin)[0, 0, i]
        kj = rotate(k.expand(1, 1, 20, 8), cos, sin)[0, 0, j]
        return qi @ kj

    torch.testing.assert_close(score(3, 7), score(10, 14))
    torch.testing.assert_close(score(0, 0), q @ k)


def test_learns_a_tiny_ctc_task(tmp_path):
    torch.manual_seed(0)
    model = build_model("conformer", preprocess.NUM_FEATURES, 5, **SMALL)
    x = torch.randn(4, 24, preprocess.NUM_FEATURES)
    lengths = torch.tensor([24, 24, 20, 16])
    targets = torch.tensor([[1, 2, 3], [2, 2, 4], [4, 1, 1], [3, 4, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        log_probs, out_lengths = model(x, lengths)
        loss = F.ctc_loss(log_probs.transpose(0, 1), targets, out_lengths, torch.full((4,), 3))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]
    path = tmp_path / "model.pt"
    torch.save(dict(model=model.state_dict(), tokens=list("_abcd"), num_features=preprocess.NUM_FEATURES,
                    config=dict(model="conformer", model_args=SMALL)), path)
    reloaded, tokens, _ = load_model(path)
    torch.testing.assert_close(reloaded(x, lengths)[0], model.eval()(x, lengths)[0])
