#!/usr/bin/env python3
"""Model size and CPU latency of the recognizers and the scorer.

    # trained checkpoints
    python scripts/benchmark.py --checkpoint A=runs/kaggle/conformer-30ep/run/best.pt \
        --checkpoint B=runs/kaggle/bigru-30ep/run/best.pt --out results/benchmark.json
    # default architectures with random weights (latency does not depend on the weights)
    python scripts/benchmark.py --untrained --out results/benchmark-untrained.json

For each model: parameters, checkpoint size, ONNX size and the largest
difference between ONNX Runtime and PyTorch; median latency of the recognizer
alone (PyTorch and ONNX Runtime) on one clip of 3, 6 and 12 s at 30 fps; and
of the full practice-mode scorer (featurize, recognizer, letter likelihood
tests, forced alignment) for a 6-letter word on a 6 s clip. Threads: --threads
(default 2, like the latency in the README).
"""
import argparse
import json
import os
import platform
import string
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fingercoach.data import fsboard, preprocess  # noqa: E402
from fingercoach.export import check_onnx, export_onnx, onnx_session  # noqa: E402
from fingercoach.models import build_model, load_model  # noqa: E402
from fingercoach.scoring import Scorer  # noqa: E402

UNTRAINED = {"conv": ("conv", {}), "A conformer": ("conformer", {}), "B bigru": ("bigru", {}),
             "B streaming": ("bigru", {"bidirectional": False})}
SECONDS = (3, 6, 12)


def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return platform.processor()


def median_ms(fn, repeats, warmup=3):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return round(1000 * float(np.median(times)), 1)


def tokens_for_untrained(data):
    path = os.path.join(data, "vocab.json")
    if os.path.exists(path):
        return fsboard.load_vocab(path)
    punctuation = list("%&'()*+,-./:=?@_~!#$;\"[]")[:22]
    return ["<blank>", " "] + punctuation + list(string.digits) + list(string.ascii_lowercase)  # 60 tokens


def benchmark(name, model, tokens, checkpoint, args, rng):
    model = model.eval()
    out = dict(params=sum(p.numel() for p in model.parameters()))
    if checkpoint:
        out["checkpoint_mb"] = round(os.path.getsize(checkpoint) / 1e6, 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.onnx")
        out["onnx_mb"] = round(export_onnx(model, path) / 1e6, 2)
        session = onnx_session(path, args.threads)
        out["onnx_max_abs_diff"] = check_onnx(model, session)
        out["latency_ms"] = {"torch": {}, "onnx": {}}
        for seconds in SECONDS:
            n = 30 * seconds
            x = rng.normal(size=(1, n, preprocess.NUM_FEATURES)).astype(np.float32)
            lengths = np.array([n], np.int64)
            xt, lt = torch.from_numpy(x), torch.from_numpy(lengths)

            def run_torch():
                with torch.no_grad():
                    model(xt, lt)

            out["latency_ms"]["torch"][f"{seconds}s"] = median_ms(run_torch, args.repeats)
            out["latency_ms"]["onnx"][f"{seconds}s"] = median_ms(
                lambda: session.run(None, dict(features=x, lengths=lengths)), args.repeats)
    scorer = Scorer(model, tokens)
    landmarks = rng.normal(size=(180, 21, 2)).astype(np.float32)
    times = np.arange(180, dtype=np.float32) / 30
    out["latency_ms"]["scorer_6_letters_6s"] = median_ms(lambda: scorer(landmarks, times, "marion"), args.repeats)
    print(f"{name}: {out['params']:,} params, ONNX {out['onnx_mb']} MB (max diff {out['onnx_max_abs_diff']:.1e}), "
          f"torch {out['latency_ms']['torch']}, onnx {out['latency_ms']['onnx']}, "
          f"scorer {out['latency_ms']['scorer_6_letters_6s']} ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--untrained", action="store_true", help="time the default architectures with random weights")
    ap.add_argument("--data", default="data/processed", help="vocab.json for --untrained, if present")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.checkpoint and not args.untrained:
        ap.error("pass --checkpoint NAME=PATH and/or --untrained")
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(0)
    results = {}
    for item in args.checkpoint:
        name, path = item.split("=", 1)
        model, tokens, config = load_model(path)
        results[name] = dict(benchmark(name, model, tokens, path, args, rng), model=config["model"],
                             model_args=config["model_args"], checkpoint=path)
    if args.untrained:
        tokens = tokens_for_untrained(args.data)
        for name, (kind, kwargs) in UNTRAINED.items():
            torch.manual_seed(0)
            model = build_model(kind, preprocess.NUM_FEATURES, len(tokens), **kwargs)
            results[name] = dict(benchmark(name, model, tokens, None, args, rng), model=kind, model_args=kwargs,
                                 weights="random")
    summary = dict(cpu=cpu_name(), threads=args.threads, repeats=args.repeats, torch=torch.__version__,
                   python=platform.python_version(), models=results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
