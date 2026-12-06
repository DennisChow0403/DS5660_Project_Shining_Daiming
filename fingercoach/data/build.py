"""Build processed splits from the OpenFS FSboard npz files.

    python -m fingercoach.data.build --openfs-dir data/openfs/fingerspelling_fsboard_raw \
        --metadata-dir FSBOARD_ROOT --out data/processed

Quality filters (sensitive content, too few frames for CTC, implausibly many
frames per character) apply only to --filter-splits (default: train), so that
validation and test stay comparable with published FSboard results. Clips with
no usable hand are dropped everywhere; val/test keep a `sensitive` flag.
"""
import argparse
import collections
import os
import time

import numpy as np

from . import fsboard, preprocess


def build_split(split, args, meta):
    path = os.path.join(args.openfs_dir, f"fsboard_{split}.npz")
    apply_filters = split in args.filter_splits
    clips, info = [], collections.defaultdict(list)
    dropped, ties = collections.Counter(), 0
    for n, (name, label, hands) in enumerate(fsboard.iter_openfs(path)):
        if args.limit and n >= args.limit:
            break
        m = meta.get(name, {})
        sensitive = bool(m.get("sensitiveContent", False))
        if apply_filters and sensitive:
            dropped["sensitive content"] += 1
            continue
        counts = sorted((0 if v is None else len(v[0]) for v in hands.values()), reverse=True)
        ties += counts[1] >= 0.8 * counts[0] > 0
        clip = preprocess.normalize_clip(hands)
        if clip is None:
            dropped["no usable hand"] += 1
            continue
        frames = len(clip.times)
        if apply_filters and frames < args.downsample * preprocess.ctc_length(label):
            dropped[f"< {args.downsample} frames per CTC step"] += 1
            continue
        if apply_filters and frames > args.max_frames_per_char * len(label):
            dropped[f"> {args.max_frames_per_char} frames per character"] += 1
            continue
        clips.append(clip)
        info["labels"].append(label)
        info["clips"].append(name)
        info["signers"].append(m.get("signerId", name.split("_")[0]))
        info["collections"].append(m.get("collectionId", ""))
        info["sensitive"].append(sensitive)

    lengths = np.array([len(c.times) for c in clips])
    hands_used = collections.Counter(c.hand for c in clips)
    mirrored = sum(c.mirrored for c in clips)
    overridden = sum(c.mirrored != (c.hand == "left") for c in clips)
    print(f"{split}: kept {len(clips)} clips, dropped {dict(dropped)}; filters {'on' if apply_filters else 'off'}")
    print(f"  signing hand label: {dict(hands_used)}; both hands with similar frame counts: {ties}")
    print(f"  mirrored: {mirrored} ({mirrored / len(clips):.1%}); label overridden by hand shape: {overridden}")
    print(f"  frames per clip p1/p50/p99: {np.percentile(lengths, [1, 50, 99]).round(0)}, total {lengths.sum():,}")
    fpc = lengths / np.array([len(l) for l in info["labels"]])
    print(f"  frames per character p1/p50/p99: {np.percentile(fpc, [1, 50, 99]).round(1)}")
    out = os.path.join(args.out, f"{split}.npz")
    fsboard.save_split(out, clips, info)
    print(f"  wrote {out} ({os.path.getsize(out) / 1e9:.2f} GB)")
    return info["labels"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--openfs-dir", required=True)
    ap.add_argument("--metadata-dir", required=True, help="FSboard root with daun_v3/metadata, dmk_v3/metadata")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--filter-splits", nargs="*", default=["train"])
    ap.add_argument("--downsample", type=int, default=2, help="largest model time stride to stay CTC-feasible for")
    ap.add_argument("--max-frames-per-char", type=float, default=40)
    ap.add_argument("--limit", type=int, default=0, help="only process the first N clips per split (debugging)")
    ap.add_argument("--splits", nargs="*", default=list(fsboard.SPLITS),
                    help="splits to build (vocab.json needs train; loading train takes about 8 GB of RAM)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    meta = fsboard.load_metadata(args.metadata_dir)
    labels = {}
    for split in args.splits:
        start = time.time()
        labels[split] = build_split(split, args, meta)
        print(f"  {time.time() - start:.0f} s")
    if "train" in labels:
        tokens = fsboard.save_vocab(os.path.join(args.out, "vocab.json"), labels["train"])
        unseen = set("".join(labels.get("validation", []) + labels.get("test", []))) - set(tokens)
        print(f"vocab: {len(tokens)} tokens incl. blank; val/test characters missing from train: {sorted(unseen)}")


if __name__ == "__main__":
    main()
