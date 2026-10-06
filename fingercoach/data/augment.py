"""Data augmentation on stage-1 landmarks. Owner: Shining.

Called by the training dataset between the stored stage-1 output and
`preprocess.featurize`:

    landmarks, times = augment(landmarks, times, rng)

Inputs are `landmarks` [T, 21, 2] float32 in clip-level palm units with
right-hand geometry, `times` [T] in seconds, and a `numpy.random.Generator`.
Return arrays of the same kinds; T may change (time stretch, frame drop).
Never mirror: that would undo the right-hand canonicalization.

Planned (see README): time stretch 0.3-1.5x, frame drop, coordinate jitter,
small affine transforms. Until it is implemented this is the identity.
"""


def augment(landmarks, times, rng):
    return landmarks, times
