"""FSboard data: metadata, OpenFS landmark files, and our processed splits.

A processed split (`data/processed/{split}.npz`, written by `fingercoach.data.build`)
stores clip-level arrays (labels, clips, signers, hands, mirrored, scales,
collections, sensitive) and per-frame arrays concatenated over clips (landmarks float16
[N, 21, 2], times, source_frames), with `offsets` [num_clips + 1] marking
where each clip starts. No pickled objects, so np.load needs no allow_pickle.
"""
import glob
import json
import os

import numpy as np

SPLITS = ("train", "validation", "test")
HANDS = ("right", "left")
BLANK = "<blank>"


def load_metadata(root):
    """clip name -> FSboard metadata record (plus 'split'), from root/*_v3/metadata/*.json."""
    meta = {}
    for path in sorted(glob.glob(os.path.join(root, "*_v3", "metadata", "*.json"))):
        split = os.path.basename(path).rsplit("-", 1)[1].removesuffix(".json")
        with open(path) as f:
            for item in json.load(f):
                meta[item["clipFilename"].removesuffix(".mp4")] = dict(item, split=split)
    return meta


def iter_openfs(path):
    """Yield (clip name, label, hands) from an OpenFS fsboard_{split}.npz.

    hands maps "right"/"left" to (poses [n, 21, 3] pixels, frame indices [n]) or None.
    """
    f = np.load(path, allow_pickle=True)
    names, words = f["vidnames"], f["words"]
    poses = {h: f[f"{h}_hand_poses"] for h in HANDS}
    frames = {h: f[f"{h}_frame_indices"] for h in HANDS}
    for i in range(len(names)):
        hands = {}
        for h in HANDS:
            p = poses[h][i][0]
            hands[h] = (p, frames[h][i]) if len(p) else None
        yield str(names[i]), str(words[i]), hands


def save_split(path, clips, info):
    """clips: list of preprocess.Clip; info: dict of per-clip lists (labels, clips, signers, ...)."""
    lengths = np.array([len(c.times) for c in clips])
    arrays = dict(
        offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        landmarks=np.concatenate([c.landmarks for c in clips]).astype(np.float16),
        times=np.concatenate([c.times for c in clips]).astype(np.float32),
        source_frames=np.concatenate([c.source_frames for c in clips]).astype(np.int32),
        hands=np.array([c.hand for c in clips]),
        mirrored=np.array([c.mirrored for c in clips]),
        scales=np.array([c.scale for c in clips], np.float32),
    )
    arrays.update({k: np.array(v) for k, v in info.items()})
    np.savez(path, **arrays)


class ProcessedSplit:
    """Random access to a processed split: split[i] -> dict for clip i."""

    def __init__(self, path):
        with np.load(path) as f:
            self.data = {k: f[k] for k in f.files}
        self.offsets = self.data["offsets"]

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        a, b = self.offsets[i], self.offsets[i + 1]
        d = self.data
        return dict(landmarks=d["landmarks"][a:b].astype(np.float32), times=d["times"][a:b],
                    source_frames=d["source_frames"][a:b], label=str(d["labels"][i]),
                    clip=str(d["clips"][i]), signer=str(d["signers"][i]), hand=str(d["hands"][i]),
                    mirrored=bool(d["mirrored"][i]))


def save_vocab(path, labels):
    """Token list with the CTC blank at index 0, then every character in `labels`."""
    tokens = [BLANK] + sorted(set("".join(labels)))
    with open(path, "w") as f:
        json.dump(tokens, f, ensure_ascii=False, indent=0)
    return tokens


def load_vocab(path):
    with open(path) as f:
        return json.load(f)


def encode(label, tokens):
    index = {t: i for i, t in enumerate(tokens)}
    return np.array([index[c] for c in label], np.int64)
