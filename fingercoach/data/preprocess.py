"""Hand-landmark preprocessing shared by training and the server.

Stage 1, `normalize_clip`: pick the signing hand, resample to a fixed frame rate
and express coordinates in clip-level palm units, mirroring hands that look
like left hands so every clip has right-hand geometry:
    p' = (p - median wrist position) / median palm size,  x' = -x' if mirrored
Stage 2, `featurize`: per-frame model features, computed after augmentation.

Whether to mirror is decided from the hand's 2D shape, not from MediaPipe's
left/right label. The label follows the body pose and is occasionally wrong
(0.3% of FSboard clips), and its meaning depends on whether the camera image
is mirrored; the shape works the same for mirrored and unmirrored frames.

Input coordinates must be isotropic pixels. OpenFS stores pixels; the web app
must multiply MediaPipe's normalized x and y by the frame width and height.
We use x and y only (MediaPipe's z is noisy), and do not normalize rotation:
H/U, K/P and G/Q differ mainly by orientation.
"""
import dataclasses

import numpy as np

NUM_LANDMARKS = 21
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17
FINGERTIPS = (4, 8, 12, 16, 20)
PALM_PAIRS = ((WRIST, INDEX_MCP), (WRIST, MIDDLE_MCP), (WRIST, PINKY_MCP), (INDEX_MCP, PINKY_MCP))
# FSboard is ~30 fps for 93% of clips; the rest (~24 fps) is within time-stretch augmentation.
TARGET_FPS = 30.0
# Shape-based handedness is decisive when at most 30% / at least 70% of frames look left.
CHIRALITY_MARGIN = 0.3
NUM_FEATURES = 2 * (2 * (NUM_LANDMARKS - 1) + 2)  # (20 local points + wrist) x (x, y), plus deltas


@dataclasses.dataclass
class Clip:
    landmarks: np.ndarray  # [T, 21, 2] float32, clip-level palm units, right-hand orientation
    times: np.ndarray  # [T] float32, seconds from the first frame of the source video/clip
    source_frames: np.ndarray  # [T] int32, source frame used for each output frame
    hand: str  # MediaPipe label of the selected track, "right" or "left"
    mirrored: bool  # whether x was flipped to get right-hand geometry
    scale: float  # palm size in source pixels


def palm_size(landmarks):
    """Per-frame palm size: mean of four palm distances, robust to foreshortening."""
    return np.mean([np.linalg.norm(landmarks[:, a, :2] - landmarks[:, b, :2], axis=-1)
                    for a, b in PALM_PAIRS], axis=0)


def articulation(landmarks):
    """How much the fingertips move relative to the wrist, in palm units."""
    rel = landmarks[:, FINGERTIPS, :2] - landmarks[:, WRIST:WRIST + 1, :2]
    return float(rel.std(axis=0).mean() / max(np.median(palm_size(landmarks)), 1e-6))


def left_looking_share(landmarks, min_area=0.05, min_frames=5):
    """Share of frames whose 2D shape looks like a left hand with the palm toward the camera.

    Uses the sign of cross(index MCP - wrist, pinky MCP - wrist) in image
    coordinates (x right, y down): negative for a right hand, positive for a
    left hand. Fingerspelling is signed palm-out, so in FSboard 95% of a clip's
    frames agree. Frames with an edge-on palm (|cross| < `min_area`, in palm
    units squared) are skipped; returns NaN if fewer than `min_frames` remain.
    """
    a = landmarks[:, INDEX_MCP, :2] - landmarks[:, WRIST, :2]
    b = landmarks[:, PINKY_MCP, :2] - landmarks[:, WRIST, :2]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    cross = cross[np.abs(cross) > min_area]
    return float(np.mean(cross > 0)) if len(cross) >= min_frames else float("nan")


def select_hand(hands, tie_ratio=0.8):
    """Name of the signing hand in {"right": (poses, frames) or None, "left": ...}, or None.

    The hand detected in more frames wins. In FSboard the other hand is usually
    only seen briefly while pressing the phone's button; if it was detected in at
    least `tie_ratio` as many frames, the hand whose fingers move more wins.
    """
    counts = {h: 0 if v is None else len(v[0]) for h, v in hands.items()}
    ranked = sorted(counts, key=counts.get, reverse=True)
    if counts[ranked[0]] == 0:
        return None
    if len(ranked) > 1 and counts[ranked[1]] >= tie_ratio * counts[ranked[0]]:
        return max(ranked[:2], key=lambda h: articulation(np.asarray(hands[h][0], np.float64)))
    return ranked[0]


def resample(frames, fps, target_fps=TARGET_FPS):
    """Map a regular grid at `target_fps` onto the detected source frames.

    Returns (positions into `frames`, grid times in seconds). A grid time whose
    nearest detected frame is too far away lies in a detection gap and is
    dropped, so missing frames are skipped rather than invented. With
    fps == target_fps this keeps exactly the detected frames.
    """
    t_src = np.asarray(frames, np.float64) / fps
    grid = np.arange(t_src[0], t_src[-1] + 0.5 / target_fps, 1.0 / target_fps)
    after = np.clip(np.searchsorted(t_src, grid), 0, len(t_src) - 1)
    before = np.clip(after - 1, 0, len(t_src) - 1)
    nearest = np.where(np.abs(t_src[before] - grid) <= np.abs(t_src[after] - grid), before, after)
    keep = np.abs(t_src[nearest] - grid) < 0.5 / fps + 0.5 / target_fps - 1e-6
    return nearest[keep], grid[keep]


def normalize_clip(hands, fps=TARGET_FPS, target_fps=TARGET_FPS, hand=None):
    """Stage 1. `hands` maps "right"/"left" to (poses [n, 21, >=2] pixels, frame indices [n]) or None.

    Pass `hand` to skip automatic selection of the track. The clip is mirrored
    if its shape clearly looks like a left hand; only when the shape is
    ambiguous does the label (`hand == "left"`) decide. Returns a `Clip`, or
    None if there is no usable hand.
    """
    hand = hand or select_hand(hands)
    if hand is None or hands.get(hand) is None or len(hands[hand][0]) == 0:
        return None
    poses, frames = hands[hand]
    poses = np.asarray(poses, np.float64)[:, :, :2]
    frames = np.asarray(frames, np.int64)
    src, times = resample(frames, fps, target_fps)
    landmarks = poses[src]
    scale = float(np.median(palm_size(landmarks)))
    if not scale > 1e-6:
        return None
    landmarks = (landmarks - np.median(landmarks[:, WRIST], axis=0)) / scale
    left_share = left_looking_share(landmarks)
    if left_share >= 1 - CHIRALITY_MARGIN:
        mirrored = True
    elif left_share <= CHIRALITY_MARGIN:
        mirrored = False
    else:  # ambiguous or NaN
        mirrored = hand == "left"
    if mirrored:
        landmarks[..., 0] *= -1
    return Clip(landmarks.astype(np.float32), times.astype(np.float32),
                frames[src].astype(np.int32), hand, mirrored, scale)


def featurize(landmarks):
    """Stage 2: [T, 21, 2] stage-1 landmarks -> [T, NUM_FEATURES] float32.

    Features: landmarks 1-20 relative to the wrist (hand shape), the wrist
    position (keeps the motion of J and Z), and frame-to-frame deltas of both.
    """
    landmarks = np.asarray(landmarks, np.float32)
    local = (landmarks[:, 1:] - landmarks[:, :1]).reshape(len(landmarks), -1)
    static = np.concatenate([local, landmarks[:, 0]], axis=1)
    delta = np.diff(static, axis=0, prepend=static[:1])
    return np.concatenate([static, delta], axis=1)


def ctc_length(label):
    """Minimum number of CTC frames for `label`: one per character plus a blank between repeats."""
    return len(label) + sum(a == b for a, b in zip(label, label[1:]))
