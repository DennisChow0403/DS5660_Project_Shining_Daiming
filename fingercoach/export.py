"""Export a recognizer to ONNX and check it against PyTorch.

    python -m fingercoach.export --checkpoint runs/kaggle/conformer-30ep/run/best.pt --out build/onnx/conformer.onnx

The graph takes features [B, T, 84] float32 and lengths [B] int64 (B and T
dynamic) and returns log_probs [B, ceil(T / stride), V] and out_lengths, the
same contract as `CTCModel.forward`. Train-set feature statistics are buffers,
so they are part of the graph. Pass unpadded clips: the bidirectional GRU of
model B packs padded batches in PyTorch, which ONNX cannot express, so in the
graph it runs over the padding (one clip at a time, as the server scores, is exact).

The TorchScript exporter is used on every torch version: the dynamo exporter, the
default from torch 2.9, cannot export the GRU and stores weights in a separate file.
"""
import argparse
import inspect
import os

import numpy as np
import torch

from .data import preprocess
from .models import load_model

OPSET = 17


def export_onnx(model, path, num_features=preprocess.NUM_FEATURES, frames=180, opset=OPSET):
    """Write `model` to `path` as ONNX. Returns the file size in bytes."""
    model = model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    features = torch.randn(1, frames, num_features)
    lengths = torch.tensor([frames])
    legacy = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    with torch.no_grad():
        torch.onnx.export(model, (features, lengths), path, input_names=["features", "lengths"],
                          output_names=["log_probs", "out_lengths"], opset_version=opset,
                          dynamic_axes={"features": {0: "batch", 1: "frames"}, "lengths": {0: "batch"},
                                        "log_probs": {0: "batch", 1: "steps"}, "out_lengths": {0: "batch"}}, **legacy)
    return os.path.getsize(path)


def onnx_session(path, threads=None):
    import onnxruntime as ort
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def check_onnx(model, session, frame_counts=(37, 180, 361), num_features=preprocess.NUM_FEATURES, seed=0):
    """Largest absolute difference of the log-probabilities between PyTorch and ONNX Runtime."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for n in frame_counts:
        x = rng.normal(size=(1, n, num_features)).astype(np.float32)
        lengths = np.array([n], np.int64)
        with torch.no_grad():
            expected, expected_lengths = model.eval()(torch.from_numpy(x), torch.from_numpy(lengths))
        got, got_lengths = session.run(None, dict(features=x, lengths=lengths))
        assert got.shape == tuple(expected.shape) and got_lengths.tolist() == expected_lengths.tolist()
        worst = max(worst, float(np.abs(got - expected.numpy()).max()))
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model, tokens, config = load_model(args.checkpoint)
    size = export_onnx(model, args.out)
    diff = check_onnx(model, onnx_session(args.out))
    print(f"{config['model']}: {args.out} ({size / 1e6:.1f} MB), max |ONNX - PyTorch| = {diff:.2e}")


if __name__ == "__main__":
    main()
