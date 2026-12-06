import pytest
import torch
import torch.nn.functional as F

from fingercoach.data import preprocess
from fingercoach.models import build_model, load_model

SMALL = dict(dim=32, conv_depth=2, hidden=24, layers=2, conv_kernel=5)


def small(bidirectional=True, vocab=10):
    torch.manual_seed(0)
    return build_model("bigru", preprocess.NUM_FEATURES, vocab, bidirectional=bidirectional, **SMALL).eval()


@pytest.mark.parametrize("bidirectional", [True, False])
def test_shapes_and_padding_invariance(bidirectional):
    model = small(bidirectional)
    a, b = torch.randn(1, 17, preprocess.NUM_FEATURES), torch.randn(1, 30, preprocess.NUM_FEATURES)
    batch = torch.nn.utils.rnn.pad_sequence([a[0], b[0]], batch_first=True)
    log_probs, out_lengths = model(batch, torch.tensor([17, 30]))
    assert log_probs.shape == (2, 15, 10) and out_lengths.tolist() == [9, 15]
    torch.testing.assert_close(log_probs.exp().sum(-1), torch.ones(2, 15))
    alone, _ = model(a, torch.tensor([17]))
    torch.testing.assert_close(log_probs[0, :9], alone[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bidirectional", [True, False])
def test_default_size_and_stride_contract(bidirectional):
    model = build_model("bigru", preprocess.NUM_FEATURES, 60, bidirectional=bidirectional)
    assert 2.9e6 < sum(p.numel() for p in model.parameters()) < 3.2e6  # model A: 3.16M
    assert model.ctc_stride == 2
    _, out_lengths = model.eval()(torch.randn(3, 21, preprocess.NUM_FEATURES), torch.tensor([21, 20, 1]))
    assert out_lengths.tolist() == [11, 10, 1]


def test_bidirectional_outputs_depend_on_later_frames():
    model = small(True)
    x = torch.randn(1, 40, preprocess.NUM_FEATURES)
    y = x.clone()
    y[:, 30:] += 1.0
    early = model(x, torch.tensor([40]))[0][0, :5]
    assert not torch.allclose(early, model(y, torch.tensor([40]))[0][0, :5])


def test_unidirectional_variant_is_causal():
    model = small(False)
    x = torch.randn(1, 40, preprocess.NUM_FEATURES)
    full, _ = model(x, torch.tensor([40]))
    prefix, _ = model(x[:, :23], torch.tensor([23]))  # frames 0..22 -> output steps 0..11
    torch.testing.assert_close(prefix[0], full[0, :12], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("chunks", [[40], [1] * 40, [3, 0, 7, 2, 11, 1, 16], [5, 5, 5, 5, 5, 5, 5, 4]])
def test_stream_matches_offline(chunks):
    model = small(False)
    x = torch.randn(2, sum(chunks), preprocess.NUM_FEATURES)
    offline, out_lengths = model(x, torch.full((2,), x.shape[1]))
    state, pieces, start = None, [], 0
    for n in chunks:
        lp, state = model.stream(x[:, start:start + n], state)
        pieces.append(lp)
        start += n
    streamed = torch.cat(pieces, dim=1)
    assert streamed.shape[1] == int(out_lengths[0])
    torch.testing.assert_close(streamed, offline, atol=1e-5, rtol=1e-5)


def test_stream_needs_the_unidirectional_variant():
    with pytest.raises(RuntimeError):
        small(True).stream(torch.randn(1, 4, preprocess.NUM_FEATURES))


@pytest.mark.parametrize("bidirectional", [True, False])
def test_learns_a_tiny_ctc_task(tmp_path, bidirectional):
    torch.manual_seed(0)
    model = build_model("bigru", preprocess.NUM_FEATURES, 5, bidirectional=bidirectional, **SMALL)
    x = torch.randn(4, 24, preprocess.NUM_FEATURES)
    lengths = torch.tensor([24, 24, 20, 16])
    targets = torch.tensor([[1, 2, 3], [2, 2, 4], [4, 1, 1], [3, 4, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(80):
        log_probs, out_lengths = model(x, lengths)
        loss = F.ctc_loss(log_probs.transpose(0, 1), targets, out_lengths, torch.full((4,), 3))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]
    path = tmp_path / "model.pt"
    args = dict(SMALL, bidirectional=bidirectional)
    torch.save(dict(model=model.state_dict(), tokens=list("_abcd"), num_features=preprocess.NUM_FEATURES,
                    config=dict(model="bigru", model_args=args)), path)
    reloaded, tokens, _ = load_model(path)
    torch.testing.assert_close(reloaded(x, lengths)[0], model.eval()(x, lengths)[0])
