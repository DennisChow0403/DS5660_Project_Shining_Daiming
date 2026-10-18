"""PyTorch dataset, length-bucketed batching and padding for CTC training."""
import numpy as np
import torch

from . import preprocess


class CTCDataset(torch.utils.data.Dataset):
    """Item i -> (features [T, NUM_FEATURES] float32, targets [L] int64, i).

    `split` is a `fsboard.ProcessedSplit`; `indices` selects a subset of its
    clips. `augment(landmarks, times, rng)` runs before `featurize`; its random
    stream depends only on (seed, epoch, item), so DataLoader workers agree.
    """

    def __init__(self, split, tokens, indices=None, augment=None, seed=0, ctc_stride=None):
        self.split = split
        self.indices = np.arange(len(split)) if indices is None else np.asarray(indices)
        self.token_index = {t: i for i, t in enumerate(tokens)}
        self.augment = augment
        self.seed = seed
        self.ctc_stride = ctc_stride
        self.epoch = 0
        offsets = split.offsets
        self.lengths = (offsets[1:] - offsets[:-1])[self.indices]
        self.batch_lengths = (augment.max_lengths(self.lengths)
                              if hasattr(augment, "max_lengths") else self.lengths.copy())
        if ctc_stride is not None:
            if not isinstance(ctc_stride, int) or ctc_stride < 1:
                raise ValueError("ctc_stride must be a positive integer")
            for i, length in enumerate(self.lengths):
                if (length + ctc_stride - 1) // ctc_stride < preprocess.ctc_length(self.label(i)):
                    raise ValueError(f"Training clip {self.indices[i]} is too short for CTC at stride {ctc_stride}")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.indices)

    def label(self, i):
        return str(self.split.data["labels"][self.indices[i]])

    def __getitem__(self, i):
        clip = self.split[self.indices[i]]
        landmarks, times = clip["landmarks"], clip["times"]
        if self.augment is not None:
            rng = np.random.default_rng([self.seed, self.epoch, int(i)])
            landmarks, times = self.augment(landmarks, times, rng)
            if self.ctc_stride is not None:
                output_length = (len(landmarks) + self.ctc_stride - 1) // self.ctc_stride
                if output_length < preprocess.ctc_length(clip["label"]):
                    # Original training clips were checked at construction.
                    landmarks, times = clip["landmarks"], clip["times"]
        features = torch.from_numpy(preprocess.featurize(landmarks))
        targets = torch.tensor([self.token_index[c] for c in clip["label"]], dtype=torch.long)
        return features, targets, i


def collate(batch):
    """Pad features to the longest clip; concatenate targets as F.ctc_loss expects."""
    features, targets, index = zip(*batch)
    return dict(
        features=torch.nn.utils.rnn.pad_sequence(features, batch_first=True),
        lengths=torch.tensor([len(f) for f in features]),
        targets=torch.cat(targets),
        target_lengths=torch.tensor([len(t) for t in targets]),
        index=torch.tensor(index),
    )


class LengthBucketBatchSampler(torch.utils.data.Sampler):
    """Batches of similar-length clips holding at most `max_frames` padded frames.

    Lengths are jittered by +-10% before sorting so that batches differ between
    epochs; batch order is shuffled. With shuffle=False batches are sorted by length.
    """

    def __init__(self, lengths, max_frames, shuffle=True, seed=0):
        self.lengths = np.asarray(lengths)
        self.max_frames = max_frames
        if max_frames <= 0 or np.any(self.lengths > max_frames):
            raise ValueError("max_frames must fit the longest clip (including augmentation expansion)")
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._batches = None

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._batches = None

    def batches(self):
        if self._batches is None:
            rng = np.random.default_rng([self.seed, self.epoch])
            keys = self.lengths * (rng.uniform(0.9, 1.1, len(self.lengths)) if self.shuffle else 1)
            batches, current, longest = [], [], 0
            for i in np.argsort(keys, kind="stable"):
                longest_if_added = max(longest, self.lengths[i])
                if current and longest_if_added * (len(current) + 1) > self.max_frames:
                    batches.append(current)
                    current, longest_if_added = [], self.lengths[i]
                current.append(int(i))
                longest = longest_if_added
            if current:
                batches.append(current)
            if self.shuffle:
                rng.shuffle(batches)
            self._batches = batches
        return self._batches

    def __iter__(self):
        return iter(self.batches())

    def __len__(self):
        return len(self.batches())
