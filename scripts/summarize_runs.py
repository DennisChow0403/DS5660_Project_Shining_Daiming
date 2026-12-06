#!/usr/bin/env python3
"""Summarize training runs, e.g. the augmentation ablation, as a markdown table and JSON.

    python scripts/summarize_runs.py "runs/kaggle/aug-*" --out results/augmentation-ablation.json

Each run folder holds config.json, metrics.jsonl and val_report.json from
fingercoach.train (directly or under run/). Runs are grouped by augmentation
mode (or --group-by another config key); per group: mean and standard
deviation over seeds of the best validation CER (on the per-epoch validation
subset), exact match and letters-only CER at the best checkpoint, the epoch
of the best CER, training time and peak GPU memory. With a "none" group, each
mode's CER difference to "none" is also paired by seed.

These are per-epoch validation-subset numbers. For the final comparison,
evaluate the best checkpoints on the full validation split with signer
bootstrap intervals: python -m fingercoach.evaluate --checkpoint none=... --checkpoint combined=...
"""
import argparse
import collections
import glob
import json
import os

import numpy as np


def load_run(path):
    base = os.path.join(path, "run") if os.path.isdir(os.path.join(path, "run")) else path
    with open(os.path.join(base, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(base, "metrics.jsonl")) as f:
        records = [json.loads(line) for line in f if line.strip()]
    evaluated = [r for r in records if r.get("val_cer") is not None]
    best = min(evaluated, key=lambda r: r["val_cer"])
    report = {}
    if os.path.exists(os.path.join(base, "val_report.json")):
        with open(os.path.join(base, "val_report.json")) as f:
            report = json.load(f)
    return dict(name=os.path.basename(os.path.normpath(path)), config=config, best_epoch=best["epoch"],
                epochs=len(records), val_cer=best["val_cer"], val_exact=best.get("val_exact"),
                letters_only_cer=report.get("letters_only", {}).get("cer"),
                train_minutes=sum(r["train_seconds"] for r in records) / 60,
                max_memory_gb=max((r.get("max_memory_gb", 0) for r in records), default=None))


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None


def fmt(mean, sd, scale=1.0, digits=2):
    if mean is None:
        return "–"
    return f"{scale * mean:.{digits}f}" + (f" ± {scale * sd:.{digits}f}" if sd is not None else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run folders or glob patterns")
    ap.add_argument("--group-by", default="augmentation")
    ap.add_argument("--out")
    args = ap.parse_args()
    paths = sorted({p for pattern in args.runs for p in glob.glob(pattern) if os.path.isdir(p)})
    runs = [load_run(p) for p in paths]
    if not runs:
        raise SystemExit("no runs found")
    groups = collections.defaultdict(list)
    for r in runs:
        groups[str(r["config"].get(args.group_by))].append(r)
    baseline = {r["config"].get("seed"): r["val_cer"] for r in groups.get("none", [])}
    summary = {}
    print(f"| {args.group_by} | runs | best val CER (%) | exact (%) | letters-only CER (%) | best epoch | "
          f"CER − none (points, paired by seed) | train min | GPU GB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, rs in sorted(groups.items(), key=lambda kv: (kv[0] != "none", kv[0])):
        diffs = [r["val_cer"] - baseline[r["config"].get("seed")] for r in rs
                 if name != "none" and r["config"].get("seed") in baseline]
        s = dict(runs=[r["name"] for r in rs], seeds=[r["config"].get("seed") for r in rs],
                 val_cer=mean_sd([r["val_cer"] for r in rs]), val_exact=mean_sd([r["val_exact"] for r in rs]),
                 letters_only_cer=mean_sd([r["letters_only_cer"] for r in rs]),
                 best_epoch=mean_sd([r["best_epoch"] for r in rs]), diff_vs_none=mean_sd(diffs) if diffs else None,
                 diff_vs_none_per_seed=diffs, train_minutes=mean_sd([r["train_minutes"] for r in rs]),
                 max_memory_gb=mean_sd([r["max_memory_gb"] for r in rs]))
        summary[name] = s
        diff = fmt(*s["diff_vs_none"], scale=100) if s["diff_vs_none"] else "–"
        print(f"| {name} | {len(rs)} | {fmt(*s['val_cer'], 100)} | {fmt(*s['val_exact'], 100, 1)} | "
              f"{fmt(*s['letters_only_cer'], 100)} | {fmt(*s['best_epoch'], digits=0)} | {diff} | "
              f"{fmt(*s['train_minutes'], digits=1)} | {fmt(*s['max_memory_gb'])} |")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(dict(group_by=args.group_by, groups=summary,
                           runs={r["name"]: {k: v for k, v in r.items() if k != "config"} for r in runs}), f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
