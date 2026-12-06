import pytest
import torch

from fingercoach.data import preprocess
from fingercoach.export import check_onnx, export_onnx, onnx_session
from fingercoach.models import build_model

pytest.importorskip("onnxruntime")

SMALL = {
    "conv": ("conv", dict(dim=32, depth=3)),
    "conformer": ("conformer", dict(dim=32, conv_depth=2, depth=2, heads=4, ff_mult=2)),
    "bigru": ("bigru", dict(dim=32, hidden=24, layers=2, conv_kernel=5)),
    "bigru-stream": ("bigru", dict(dim=32, hidden=24, layers=2, conv_kernel=5, bidirectional=False)),
}


@pytest.mark.parametrize("name", SMALL)
def test_onnx_matches_pytorch_for_any_length(tmp_path, name):
    torch.manual_seed(0)
    kind, kwargs = SMALL[name]
    model = build_model(kind, preprocess.NUM_FEATURES, 12, **kwargs).eval()
    path = tmp_path / f"{name}.onnx"
    assert export_onnx(model, str(path), frames=50) > 0
    assert check_onnx(model, onnx_session(str(path)), frame_counts=(1, 17, 50, 123)) < 1e-4
