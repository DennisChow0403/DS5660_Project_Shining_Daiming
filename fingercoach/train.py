"""Train a CTC recognizer on the processed FSboard splits.

    python -m fingercoach.train --data data/processed --model conv --out runs/conv
    python -m fingercoach.train --data data/processed --model conv --out runs/overfit \
        --overfit 100 --epochs 150 --max-frames 4000

--overfit N trains and evaluates on the same N training clips without
augmentation: a pipeline sanity check that should reach a CER near 0.
The test split is never touched here.

Writes to --out: config.json, metrics.jsonl (one line per epoch, including
seconds per epoch for the compute budget), best.pt / last.pt, and for the
best checkpoint val_report.json (per collection, letters only) and val_samples.txt.
"""
import argparse
from dataclasses import asdict
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import ctc, metrics
from .data import augment as augmentation
from .data import dataset, fsboard, preprocess
from .models import build_model


def feature_stats(ds, n=2000, seed=0):
    """Per-feature mean and std over up to n clips (no augmentation)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ds), min(n, len(ds)), replace=False)
    feats = np.concatenate([preprocess.featurize(ds.split[ds.indices[i]]["landmarks"]) for i in pick])
    return feats.mean(0), feats.std(0)


def run_epoch(model, loader, device, amp, optimizer=None, scheduler=None, scaler=None, tokens=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise decodes.

    Returns (mean CTC loss per clip, frames seen, hypotheses, dataset indices).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, clips, frames, hyps, indices = 0.0, 0, 0, [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            x, lengths = batch["features"].to(device, non_blocking=True), batch["lengths"].to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                log_probs, out_lengths = model(x, lengths)
            loss = F.ctc_loss(log_probs.float().transpose(0, 1), batch["targets"].to(device), out_lengths,
                              batch["target_lengths"].to(device), blank=ctc.BLANK, zero_infinity=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            else:
                hyps += ctc.greedy_decode(log_probs, out_lengths, tokens)
                indices += batch["index"].tolist()
            n = len(lengths)
            total_loss += loss.item() * n
            clips += n
            frames += int(batch["lengths"].sum())
    return total_loss / max(1, clips), frames, hyps, indices


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data/processed", help="folder with {train,validation}.npz and vocab.json")
    ap.add_argument("--model", default="conv")
    ap.add_argument("--model-args", default="{}", help='JSON, e.g. \'{"dim": 256}\'')
    ap.add_argument("--augmentation", choices=augmentation.MODES, default="none",
                    help="online train-only augmentation; default preserves the baseline")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    ap.add_argument("--max-frames", type=int, default=30000, help="padded frames per batch")
    ap.add_argument("--train-subset", type=int, default=0, help="random subset of training clips (0 = all)")
    ap.add_argument("--val-subset", type=int, default=3000, help="validation clips used each epoch (0 = all)")
    ap.add_argument("--overfit", type=int, default=0, help="train and evaluate on the same N training clips")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (use 0 on macOS)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    amp = device.type == "cuda" and not args.no_amp
    tokens = fsboard.load_vocab(os.path.join(args.data, "vocab.json"))
    train_split = fsboard.ProcessedSplit(os.path.join(args.data, "train.npz"))
    model_args = json.loads(args.model_args)
    model = build_model(args.model, preprocess.NUM_FEATURES, len(tokens), **model_args)
    # Models must declare the ceil(T / stride) output-length contract.
    ctc_stride = model.ctc_stride
    rng = np.random.default_rng(args.seed)
    if args.overfit:
        train_idx = rng.choice(len(train_split), args.overfit, replace=False)
        val_split, val_idx, augment = train_split, train_idx, None
    else:
        train_idx = rng.choice(len(train_split), args.train_subset, replace=False) if args.train_subset else None
        val_split = fsboard.ProcessedSplit(os.path.join(args.data, "validation.npz"))
        val_idx = None
        if args.val_subset and args.val_subset < len(val_split):
            val_idx = np.random.default_rng(args.seed + 1).choice(len(val_split), args.val_subset, replace=False)
        augment = augmentation.Augmenter(args.augmentation)
    train_ds = dataset.CTCDataset(train_split, tokens, train_idx, augment=augment, seed=args.seed, ctc_stride=ctc_stride)
    val_ds = dataset.CTCDataset(val_split, tokens, val_idx)
    train_sampler = dataset.LengthBucketBatchSampler(train_ds.batch_lengths, args.max_frames, seed=args.seed)
    val_sampler = dataset.LengthBucketBatchSampler(val_ds.lengths, args.max_frames, shuffle=False)

    def loader(ds, sampler):
        return torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=dataset.collate,
                                           num_workers=args.workers, pin_memory=device.type == "cuda")

    model.set_feature_stats(*feature_stats(train_ds, seed=args.seed))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_sampler) * args.epochs
    warmup = max(1, int(args.warmup * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    scaler = (torch.amp.GradScaler(device.type, enabled=amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=amp))  # torch < 2.3, e.g. the last Intel-Mac build

    os.makedirs(args.out, exist_ok=True)
    config = dict(vars(args), augmentation_config=asdict(augment) if augment else asdict(augmentation.Augmenter("none")),
                  model_args=model_args, params=sum(p.numel() for p in model.parameters()),
                  device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                  train_clips=len(train_ds), val_clips=len(val_ds), train_frames=int(train_ds.lengths.sum()))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config))

    def save(name, epoch, val_cer):
        torch.save(dict(model=model.state_dict(), config=config, tokens=tokens, num_features=preprocess.NUM_FEATURES,
                        epoch=epoch, val_cer=val_cer), os.path.join(args.out, name))

    best_cer = math.inf
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        train_sampler.set_epoch(epoch)
        start = time.time()
        train_loss, frames, _, _ = run_epoch(model, loader(train_ds, train_sampler), device, amp,
                                             optimizer, scheduler, scaler)
        seconds = time.time() - start
        record = dict(epoch=epoch, train_loss=round(train_loss, 4), train_seconds=round(seconds, 1),
                      frames_per_second=round(frames / seconds), lr=scheduler.get_last_lr()[0])
        val_cer = None
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            start = time.time()
            val_loss, _, hyps, idx = run_epoch(model, loader(val_ds, val_sampler), device, amp, tokens=tokens)
            refs = [val_ds.label(i) for i in idx]
            overall = metrics.evaluate(refs, hyps)["overall"]
            val_cer = overall["cer"]
            record.update(val_loss=round(val_loss, 4), val_cer=round(val_cer, 4), val_exact=round(overall["exact"], 4),
                          val_seconds=round(time.time() - start, 1), sample=f"{refs[-1]!r} -> {hyps[-1]!r}")
            if val_cer < best_cer:
                best_cer = val_cer
                save("best.pt", epoch, val_cer)
        if device.type == "cuda":
            record["max_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        print(json.dumps(record), flush=True)
        with open(os.path.join(args.out, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")
        save("last.pt", epoch, val_cer)

    # Detailed report for the best checkpoint.
    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location=device, weights_only=False)["model"])
    _, _, hyps, idx = run_epoch(model, loader(val_ds, val_sampler), device, amp, tokens=tokens)
    refs = [val_ds.label(i) for i in idx]
    groups = [str(val_split.data["collections"][val_ds.indices[i]]) for i in idx]
    report = metrics.evaluate(refs, hyps, groups)
    with open(os.path.join(args.out, "val_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "val_samples.txt"), "w") as f:
        for r, h in list(zip(refs, hyps))[:: max(1, len(refs) // 50)]:
            f.write(f"{r!r}\t{h!r}\n")
    print(json.dumps(dict(best_val=report["overall"], letters_only=report["letters_only"])))


if __name__ == "__main__":
    main()
