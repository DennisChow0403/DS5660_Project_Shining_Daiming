"""Online augmentation of normalized [T,21,2] landmarks, before featurize.

Spatial transforms share parameters across a clip and never mirror. Temporal
resampling skips interpolation across detection gaps. Speed > 1 means faster.
All randomness comes from the supplied Generator; inputs are never modified.
"""
from dataclasses import asdict, dataclass

import numpy as np

MODES = ("none", "spatial", "temporal", "combined")


@dataclass(frozen=True)
class Augmenter:
    mode: str = "combined"
    spatial_probability: float = 0.8
    rotation_degrees: float = 5.0
    scale_min: float = 0.95
    scale_max: float = 1.05
    jitter_std: float = 0.005
    temporal_probability: float = 0.8
    speed_min: float = 0.8
    speed_max: float = 1.2
    drop_max: float = 0.05
    gap_seconds: float = 1.5 / 30

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unknown augmentation mode: {self.mode}")
        values = list(asdict(self).values())[1:]
        if not all(np.isfinite(v) for v in values):
            raise ValueError("Augmentation parameters must be finite")
        if not (0 <= self.spatial_probability <= 1 and 0 <= self.temporal_probability <= 1):
            raise ValueError("Probabilities must be in [0, 1]")
        if not (0 < self.scale_min <= self.scale_max and 0 < self.speed_min <= self.speed_max):
            raise ValueError("Scale and speed ranges must be positive and ordered")
        if self.rotation_degrees < 0 or self.jitter_std < 0 or not 0 <= self.drop_max < 1 or self.gap_seconds <= 0:
            raise ValueError("Invalid rotation, noise, drop or gap parameter")

    @property
    def changes_length(self):
        return self.mode in ("temporal", "combined")

    def max_lengths(self, lengths):
        """Conservative upper bound including a possible unaugmented fallback."""
        lengths = np.asarray(lengths)
        if not self.changes_length:
            return lengths.copy()
        return np.maximum(lengths, np.ceil((lengths - 1) / self.speed_min).astype(np.int64) + 1)

    def __call__(self, landmarks, times, rng):
        x = np.array(landmarks, dtype=np.float32, copy=True)
        t = np.array(times, dtype=np.float32, copy=True)
        if x.ndim != 3 or x.shape[1:] != (21, 2) or t.shape != (len(x),) or not len(x):
            raise ValueError("Expected nonempty landmarks [T,21,2] and times [T]")
        if not np.isfinite(x).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Expected finite landmarks and strictly increasing times")
        if self.changes_length and len(x) > 1 and rng.random() < self.temporal_probability:
            speed = rng.uniform(self.speed_min, self.speed_max)
            new_x, new_t = stretch(x, t, speed, self.gap_seconds)
            keep = rng.random(len(new_x)) >= rng.uniform(0, self.drop_max)
            keep[0] = keep[-1] = True
            x, t = new_x[keep].astype(np.float32), new_t[keep].astype(np.float32)
        if self.mode in ("spatial", "combined") and rng.random() < self.spatial_probability:
            angle = np.deg2rad(rng.uniform(-self.rotation_degrees, self.rotation_degrees))
            rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                 [np.sin(angle), np.cos(angle)]], dtype=np.float32)
            x = (x @ rotation.T) * rng.uniform(self.scale_min, self.scale_max)
            x += rng.normal(0, self.jitter_std, x.shape).astype(np.float32)
        return x.astype(np.float32), t.astype(np.float32)


def stretch(landmarks, times, speed, gap_seconds=Augmenter.gap_seconds):
    """Play a clip `speed` times faster (> 1) or slower (< 1), deterministically.

    Linear interpolation along the frame axis to ceil((T - 1) / speed) + 1
    frames; times are scaled by 1 / speed. Interpolated frames between two
    source frames more than `gap_seconds` apart are dropped, so detection gaps
    stay gaps. Used by temporal augmentation and the robustness evaluation.
    """
    x = np.asarray(landmarks, np.float32)
    t = np.asarray(times, np.float32)
    positions = np.linspace(0, len(x) - 1, int(np.ceil((len(x) - 1) / speed)) + 1)
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    # Keep observed frames, but never invent poses inside detection gaps.
    keep = (lo == hi) | ((t[hi] - t[lo]) <= gap_seconds)
    lo, hi, positions = lo[keep], hi[keep], positions[keep]
    weight = positions - lo
    new_x = x[lo] * (1 - weight[:, None, None]) + x[hi] * weight[:, None, None]
    new_t = t[lo] * (1 - weight) + t[hi] * weight
    return new_x, t[0] + (new_t - t[0]) / speed


def augment(landmarks, times, rng):
    """Backward-compatible three-argument entry point using combined defaults."""
    return Augmenter()(landmarks, times, rng)
