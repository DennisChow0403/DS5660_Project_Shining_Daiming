#!/usr/bin/env python3
"""Sanity-check the OpenFS re-extraction of FSboard hand landmarks.

OpenFS (https://github.com/AIRC-KETI/OpenFS) re-ran MediaPipe Holistic on the
FSboard videos because the landmarks shipped with FSboard v13 are corrupted
(see README.md). Each fsboard_{train,validation,test}.npz holds per clip:
vidnames, words, {right,left}_hand_poses ({0: [n, 21, 3]}; x, y in pixels,
z raw) and {right,left}_frame_indices.

Checks:
  1. structure: shapes, frame indices, finite values
  2. values: pixel ranges, z range, hand anatomy (no "3 clusters" signature)
  3. metadata: coverage of FSboard clips, phrases, signer-disjoint splits
  4. agreement with Google's landmarks: FSboard v13 still holds the true
     x/y/z of hand landmarks 0-6, so for clips in the given shards we compare
     them with OpenFS, searching over frame offset and image orientation.

Usage:
    python scripts/check_openfs.py --openfs-dir data/openfs/fingerspelling_fsboard_raw \
        --metadata-dir FSBOARD_ROOT [--shards SHARD ...] [--plot hands.png]
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
import pyarrow.feather as feather

from inspect_fsboard import parse, values

SPLITS = ("train", "validation", "test")
HANDS = ("right", "left")
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]
# OpenFS pixel (u, v) -> normalized (x, y) in the frame Google used (W x H).
ORIENTATIONS = {
    "identity": lambda u, v, W, H: (u / W, v / H),
    "rotated 90 cw": lambda u, v, W, H: (v / W, 1 - u / H),
    "rotated 90 ccw": lambda u, v, W, H: (1 - v / W, u / H),
    "rotated 180": lambda u, v, W, H: (1 - u / W, 1 - v / H),
    "mirrored": lambda u, v, W, H: (1 - u / W, v / H),
}

verdicts = []


def verdict(status, message):
    verdicts.append((status, message))
    print(f"[{status}] {message}")


def q(a, qs=(0.01, 0.5, 0.99), fmt="{:.3g}"):
    return " / ".join(fmt.format(np.quantile(a, p)) for p in qs)


def signer(clip):
    return clip.split("_")[0]


def load_metadata(root):
    """clip stem -> metadata record (with 'split'), from FSboard's metadata JSONs."""
    meta = {}
    for path in sorted(glob.glob(os.path.join(root, "*_v3", "metadata", "*.json"))):
        split = os.path.basename(path).rsplit("-", 1)[1].removesuffix(".json")
        with open(path) as f:
            for item in json.load(f):
                meta[item["clipFilename"].removesuffix(".mp4")] = dict(item, split=split)
    return meta


def video_name_to_clip(video_name):
    """'f896_833_20220725_210046_828.611_832.078.mp4' -> 'f896_833_20220725_210046_828611_832078'."""
    prefix, start, end = video_name.removesuffix(".mp4").rsplit("_", 2)
    return f"{prefix}_{round(float(start) * 1000)}_{round(float(end) * 1000)}"


def load_google(shards):
    """clip stem -> Google's landmarks 0-6 per hand ([T, 7, 3], NaN if missing) + frame info."""
    out = {}
    for shard in shards:
        column = feather.read_table(shard, columns=["serialized"]).column("serialized")
        for s in column:
            ctx, lists = parse(s.as_py())
            hands = {}
            for hand in HANDS:
                frames = lists[f"x_{hand}_hand"].feature
                arr = np.full((len(frames), 7, 3), np.nan)
                for t, feature in enumerate(frames):
                    v = values(feature)
                    if v:  # the x list is really the flattened x0, y0, z0, ..., x6, y6, z6
                        arr[t] = np.reshape(v[:21], (7, 3))
                hands[hand] = arr
            out[video_name_to_clip(ctx["video_name"])] = dict(
                W=ctx["image/width"], H=ctx["image/height"], fps=ctx["image/frame_rate"], hands=hands)
    return out


def check_split(path, split, meta, google, rng, n_sample):
    print(f"\n===== {split}: {path} ({os.path.getsize(path) / 1e9:.2f} GB) =====")
    f = np.load(path, allow_pickle=True)
    names = [str(v) for v in f["vidnames"]]
    words = [str(w) for w in f["words"]]
    n_clips = len(names)
    print(f"clips: {n_clips}, keys: {sorted(f.files)}")
    sample = set(rng.choice(n_clips, min(n_sample, n_clips), replace=False).tolist())

    problems = collections.Counter()
    n_frames = {}
    last_frame = np.full(n_clips, -1)
    xy, z, spread, max_bone, palm_cv = [], [], [], [], []
    matched = collections.defaultdict(dict)
    plot_hands = []
    for hand in HANDS:
        poses_all = f[f"{hand}_hand_poses"]
        idx_all = f[f"{hand}_frame_indices"]
        n_frames[hand] = np.zeros(n_clips, int)
        for i in range(n_clips):
            poses = np.asarray(poses_all[i][0], np.float64)
            idx = np.asarray(idx_all[i]).astype(int)
            if len(poses) == 0:
                continue
            n_frames[hand][i] = len(poses)
            if poses.ndim != 3 or poses.shape[1:] != (21, 3):
                problems[f"{hand}: bad shape"] += 1
                continue
            if len(idx) != len(poses):
                problems[f"{hand}: index/pose length mismatch"] += 1
            elif idx.min() < 0 or np.any(np.diff(idx) <= 0):
                problems[f"{hand}: frame indices not strictly increasing"] += 1
            if not np.isfinite(poses).all():
                problems[f"{hand}: non-finite values"] += 1
            last_frame[i] = max(last_frame[i], idx.max())
            if names[i] in google:
                matched[names[i]][hand] = (poses, idx)
            if i in sample:
                xy.append(poses[::5, :, :2].reshape(-1, 2))
                z.append(poses[::5, :, 2].ravel())
                palm = np.linalg.norm(poses[:, 9, :2] - poses[:, 0, :2], axis=-1)
                ok = palm > 1
                if ok.sum() >= 5:
                    bones = np.stack([np.linalg.norm(poses[:, a, :2] - poses[:, b, :2], axis=-1)
                                      for a, b in BONES], -1)[ok]
                    extent = np.linalg.norm(poses[ok, :, :2].max(1) - poses[ok, :, :2].min(1), axis=-1)
                    spread.append(extent / palm[ok])
                    max_bone.append(bones.max(-1) / palm[ok])
                    palm_cv.append(palm[ok].std() / palm[ok].mean())
                if len(plot_hands) < 6 and len(poses) > 20:
                    plot_hands.append((names[i], words[i], hand, poses[len(poses) // 2]))
        del poses_all, idx_all

    # 1. structure
    both_empty = int(((n_frames["right"] == 0) & (n_frames["left"] == 0)).sum())
    print(f"clips with right hand: {(n_frames['right'] > 0).sum()}, left hand: {(n_frames['left'] > 0).sum()}, "
          f"neither: {both_empty}")
    if problems:
        verdict("FAIL", f"{split}: structural problems {dict(problems)}")
    else:
        verdict("PASS", f"{split}: all pose arrays are [n,21,3], finite, with matching strictly increasing frame indices")

    # 2. values
    xy, z = np.concatenate(xy), np.concatenate(z)
    spread, max_bone = np.concatenate(spread), np.concatenate(max_bone)
    print(f"sampled clips: {len(sample)}; percentiles p1 / p50 / p99:")
    print(f"  x pixels: {q(xy[:, 0])}   y pixels: {q(xy[:, 1])}   z: {q(z)}")
    print(f"  hand extent / palm length: {q(spread)}   longest bone / palm: {q(max_bone)}")
    print(f"  palm-length CV within a clip: {q(np.array(palm_cv))}")
    tiny = np.mean(np.abs(xy) < 1)
    if tiny < 0.001 and np.quantile(np.abs(z), 0.99) < 1:
        verdict("PASS", f"{split}: x/y are pixel-scale and z is small; no interleaving signature "
                        f"({tiny:.2%} of x/y values in (-1, 1))")
    else:
        verdict("FAIL", f"{split}: {tiny:.2%} of x/y values in (-1, 1) or z too large: possible interleaving")
    frac = np.mean((spread > 1.0) & (spread < 4.0))
    verdict("PASS" if frac > 0.95 else "WARN",
            f"{split}: {frac:.1%} of sampled frames have hand extent between 1 and 4 palm lengths")

    # 3. metadata
    fpc = (last_frame[last_frame >= 0] + 1) / np.maximum(1, [len(w) for w, lf in zip(words, last_frame) if lf >= 0])
    print(f"  frames per character (last detected frame + 1): {q(fpc)}")
    if meta:
        expected = {k for k, m in meta.items() if m["split"] == split}
        found = [n for n in names if n in meta]
        wrong_split = sum(meta[n]["split"] != split for n in found)
        phrase_ok = np.mean([meta[n]["phrase"] == w for n, w in zip(names, words) if n in meta])
        coverage = len(expected & set(names)) / max(1, len(expected))
        print(f"  FSboard metadata clips in this split: {len(expected)}; OpenFS has {coverage:.1%} of them; "
              f"{n_clips - len(found)} OpenFS clips not in metadata")
        verdict("PASS" if wrong_split == 0 else "FAIL", f"{split}: {wrong_split} clips belong to another official split")
        verdict("PASS" if phrase_ok > 0.999 else "FAIL", f"{split}: {phrase_ok:.2%} of words equal the metadata phrase")
        verdict("PASS" if coverage > 0.95 else "WARN", f"{split}: covers {coverage:.1%} of the official clips")
    return dict(names=names, signers={signer(n) for n in names}, matched=matched, plot=plot_hands)


def compare_with_google(matched, google, meta):
    """Best (orientation, offset) per clip/hand and the landmark error there."""
    rows = []
    for clip, hands in matched.items():
        g = google[clip]
        W, H = g["W"], g["H"]
        for hand, (poses, idx) in hands.items():
            G = g["hands"][hand][:, :, :2]
            best = None
            for name, fn in ORIENTATIONS.items():
                x, y = fn(poses[:, :7, 0], poses[:, :7, 1], W, H)
                P = np.stack([x, y], -1)
                for offset in range(-15, 121):
                    t = idx - offset
                    ok = (t >= 0) & (t < len(G))
                    if ok.sum() < 10:
                        continue
                    d = P[ok] - G[t[ok]]
                    good = ~np.isnan(d[:, 0, 0])
                    if good.sum() < 10:
                        continue
                    # error in units of image height, averaged over landmarks 0-6
                    err = np.median(np.hypot(d[good, :, 0] * W / H, d[good, :, 1]).mean(-1))
                    if best is None or err < best[0]:
                        best = (err, name, offset, int(good.sum()))
            if best is None:
                continue
            m = meta.get(clip)
            expected = round((m["annotationStartTimeS"] - m["clipStartTimeS"]) * g["fps"]) if m else None
            rows.append(dict(clip=clip, hand=hand, err=best[0], orientation=best[1], offset=best[2],
                             frames=best[3], expected_offset=expected))
    return rows


def plot(hands, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(hands), figsize=(3 * len(hands), 3.4))
    for ax, (clip, word, hand, p) in zip(np.atleast_1d(axes), hands):
        for a, b in BONES:
            ax.plot(p[[a, b], 0], p[[a, b], 1], "-", color="#4269d0", lw=2)
        ax.plot(p[:, 0], p[:, 1], "o", color="#ff725c", ms=3)
        ax.set_title(f"{word[:18]}\n{hand} hand", fontsize=9)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--openfs-dir", required=True, help="folder with fsboard_{train,validation,test}.npz")
    ap.add_argument("--metadata-dir", help="FSboard root containing daun_v3/metadata and dmk_v3/metadata")
    ap.add_argument("--shards", nargs="*", default=[], help="FSboard v13 landmark shards for check 4")
    ap.add_argument("--sample", type=int, default=2000, help="clips per split for value statistics")
    ap.add_argument("--plot", help="save skeletons of a few test-split hands to this PNG")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    meta = load_metadata(args.metadata_dir) if args.metadata_dir else {}
    google = load_google(args.shards)
    print(f"metadata clips: {len(meta)}; Google reference clips from shards: {len(google)}")

    results = {}
    for split in SPLITS:
        path = os.path.join(args.openfs_dir, f"fsboard_{split}.npz")
        if os.path.exists(path):
            results[split] = check_split(path, split, meta, google, rng, args.sample)
        else:
            verdict("WARN", f"missing {path}")

    print("\n===== across splits =====")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if a in results and b in results:
            shared_signers = results[a]["signers"] & results[b]["signers"]
            shared_clips = set(results[a]["names"]) & set(results[b]["names"])
            verdict("PASS" if not shared_signers and not shared_clips else "FAIL",
                    f"{a} vs {b}: {len(shared_signers)} shared signers, {len(shared_clips)} shared clips")

    if google:
        print("\n===== agreement with Google's landmarks 0-6 (FSboard v13) =====")
        matched = {}
        for r in results.values():
            matched.update(r["matched"])
        rows = compare_with_google(matched, google, meta)
        print(f"compared clip-hands: {len(rows)} (clips: {len({r['clip'] for r in rows})} of {len(google)})")
        if rows:
            err = np.array([r["err"] for r in rows])
            orient = collections.Counter(r["orientation"] for r in rows)
            off = [r["offset"] - r["expected_offset"] for r in rows if r["expected_offset"] is not None]
            print(f"  best orientation: {dict(orient)}")
            print(f"  median landmark error (fraction of image height) p5 / p50 / p95: {q(err, (0.05, 0.5, 0.95))}")
            if off:
                print(f"  found offset - offset expected from metadata, p5 / p50 / p95: {q(np.array(off), (0.05, 0.5, 0.95), '{:.0f}')}")
            share = orient.most_common(1)[0][1] / len(rows)
            verdict("PASS" if orient.most_common(1)[0][0] == "identity" and share > 0.95 else "FAIL",
                    f"orientation: {share:.1%} of clip-hands match best as '{orient.most_common(1)[0][0]}'")
            verdict("PASS" if np.median(err) < 0.01 else "WARN",
                    f"OpenFS vs Google landmarks 0-6: median error {np.median(err):.4f} of image height")

    if args.plot and "test" in results:
        plot(results["test"]["plot"], args.plot)

    print("\n===== summary =====")
    for status, message in verdicts:
        print(f"[{status}] {message}")


if __name__ == "__main__":
    main()
