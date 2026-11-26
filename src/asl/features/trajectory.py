"""Temporal trajectory feature extraction and symmetric mirroring for dynamic ASL signs."""

from typing import Any, List, Optional, Tuple
import numpy as np

from asl.features.normalization import (
    FEATURE_VECTOR_SIZE,
    FLOATS_PER_COORDINATE,
    FLOATS_PER_HAND,
    POINTS_PER_HAND,
    _get_coord,
    _get_handedness,
    _get_landmarks,
    _get_score,
)

TRAJECTORY_WINDOW_SIZE: int = 24
MOTION_FEATURES_PER_FRAME: int = 12
TRAJECTORY_FEATURE_DIM: int = FEATURE_VECTOR_SIZE + MOTION_FEATURES_PER_FRAME
ANCHORS_DIM: int = 8
MIN_PALM_SCALE: float = 1e-4


def _select_best_hands(hands: List[Any]) -> Tuple[Optional[Any], Optional[Any]]:
    """Select the highest-confidence Left and Right hand detections."""
    best_left: Optional[Any] = None
    best_right: Optional[Any] = None

    for hand in hands:
        landmarks = _get_landmarks(hand)
        if len(landmarks) != POINTS_PER_HAND:
            continue

        handedness = _get_handedness(hand)
        score = _get_score(hand)

        if handedness == "Left":
            if best_left is None or score > _get_score(best_left):
                best_left = hand
        elif handedness == "Right":
            if best_right is None or score > _get_score(best_right):
                best_right = hand

    return best_left, best_right


def _write_anchor_slot(anchors: np.ndarray, offset: int, landmarks: List[Any]) -> None:
    """Write wrist origin (P0) and rigid palm scale ||P9 - P0|| for a hand slot."""
    p0 = landmarks[0]
    p9 = landmarks[9]

    p0_x = _get_coord(p0, "x")
    p0_y = _get_coord(p0, "y")
    p0_z = _get_coord(p0, "z")

    p9_x = _get_coord(p9, "x")
    p9_y = _get_coord(p9, "y")
    p9_z = _get_coord(p9, "z")

    if not np.all(np.isfinite([p0_x, p0_y, p0_z, p9_x, p9_y, p9_z])):
        raise ValueError("Hand landmark coordinates for anchor extraction must be finite")

    dx9 = p9_x - p0_x
    dy9 = p9_y - p0_y
    dz9 = p9_z - p0_z
    d_palm = float(np.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9))

    anchors[offset] = np.float32(p0_x)
    anchors[offset + 1] = np.float32(p0_y)
    anchors[offset + 2] = np.float32(p0_z)
    anchors[offset + 3] = np.float32(d_palm)


def extract_hand_anchors(hands: List[Any]) -> np.ndarray:
    """
    Extract 8-float global hand anchors [L_x0, L_y0, L_z0, L_dPalm, R_x0, R_y0, R_z0, R_dPalm].
    Absent slots remain 0.0. Uses identical Slot 0 (Left) / Slot 1 (Right) selection as normalize_frame.
    """
    anchors = np.zeros(ANCHORS_DIM, dtype=np.float32)
    best_left, best_right = _select_best_hands(hands)

    if best_left is not None:
        _write_anchor_slot(anchors, 0, _get_landmarks(best_left))
    if best_right is not None:
        _write_anchor_slot(anchors, 4, _get_landmarks(best_right))

    return anchors


def build_trajectory_tensor(frames_128: np.ndarray, anchors_8: np.ndarray) -> np.ndarray:
    """
    Combine (T, 128) normalized hand frames with (T, 8) global wrist anchors into a (T, 140)
    float32 tensor containing 12 palm-scaled wrist velocity and window-centered trajectory features.
    Rejects non-finite inputs with ValueError (mitigating T-03-01).
    """
    frames = np.asarray(frames_128, dtype=np.float32)
    anchors = np.asarray(anchors_8, dtype=np.float32)

    if frames.ndim != 2 or frames.shape[1] != FEATURE_VECTOR_SIZE:
        raise ValueError(
            f"frames_128 must have shape (T, {FEATURE_VECTOR_SIZE}), got {frames.shape}"
        )
    if anchors.ndim != 2 or anchors.shape != (frames.shape[0], ANCHORS_DIM):
        raise ValueError(
            f"anchors_8 must have shape ({frames.shape[0]}, {ANCHORS_DIM}), got {anchors.shape}"
        )
    if not np.all(np.isfinite(frames)) or not np.all(np.isfinite(anchors)):
        raise ValueError("frames_128 and anchors_8 must contain only finite float values")

    num_frames = frames.shape[0]
    out = np.zeros((num_frames, TRAJECTORY_FEATURE_DIM), dtype=np.float32)
    if num_frames == 0:
        return out

    out[:, :FEATURE_VECTOR_SIZE] = frames
    min_scale = np.float32(MIN_PALM_SCALE)

    for flag_idx, anchor_off, out_off in ((63, 0, 128), (127, 4, 134)):
        present = frames[:, flag_idx] == 1.0
        if not np.any(present):
            continue

        active_pos = anchors[present, anchor_off : anchor_off + 3]
        active_palm = anchors[present, anchor_off + 3]

        mean_pos = np.mean(active_pos, axis=0, dtype=np.float32)
        mean_palm_raw = np.mean(active_palm, dtype=np.float32)
        mean_palm = np.maximum(mean_palm_raw, min_scale)

        for t in range(num_frames):
            if not present[t]:
                continue
            pos_t = anchors[t, anchor_off : anchor_off + 3]
            scale_t = np.maximum(anchors[t, anchor_off + 3], min_scale)
            out[t, out_off + 3 : out_off + 6] = (pos_t - mean_pos) / mean_palm
            if t > 0 and present[t - 1]:
                pos_prev = anchors[t - 1, anchor_off : anchor_off + 3]
                out[t, out_off : out_off + 3] = (pos_t - pos_prev) / scale_t

    return out


def mirror_sequence(seq_140: np.ndarray) -> np.ndarray:
    """
    Symmetrically mirror a (T, 140) trajectory sequence across the horizontal x-axis:
    - Swaps static Slot 0 (0..63) and Slot 1 (64..127) with x -> -x.
    - Swaps motion features Slot 0 (128..133) and Slot 1 (134..139) while negating
      x velocity (128, 134) and x centered position (131, 137).
    """
    seq = np.asarray(seq_140, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] != TRAJECTORY_FEATURE_DIM:
        raise ValueError(
            f"seq_140 must have shape (T, {TRAJECTORY_FEATURE_DIM}), got {seq.shape}"
        )
    if not np.all(np.isfinite(seq)):
        raise ValueError("seq_140 must contain only finite float values")

    mirrored = np.zeros_like(seq, dtype=np.float32)
    slot0_mask = seq[:, 63] == 1.0
    slot1_mask = seq[:, 127] == 1.0

    # Slot 0 (Left) -> Slot 1 (Right)
    if np.any(slot0_mask):
        for i in range(POINTS_PER_HAND):
            src_base = i * FLOATS_PER_COORDINATE
            dst_base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            mirrored[slot0_mask, dst_base] = -seq[slot0_mask, src_base]
            mirrored[slot0_mask, dst_base + 1] = seq[slot0_mask, src_base + 1]
            mirrored[slot0_mask, dst_base + 2] = seq[slot0_mask, src_base + 2]
        mirrored[slot0_mask, 127] = np.float32(1.0)

        mirrored[slot0_mask, 134] = -seq[slot0_mask, 128]
        mirrored[slot0_mask, 135:137] = seq[slot0_mask, 129:131]
        mirrored[slot0_mask, 137] = -seq[slot0_mask, 131]
        mirrored[slot0_mask, 138:140] = seq[slot0_mask, 132:134]

    # Slot 1 (Right) -> Slot 0 (Left)
    if np.any(slot1_mask):
        for i in range(POINTS_PER_HAND):
            src_base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            dst_base = i * FLOATS_PER_COORDINATE
            mirrored[slot1_mask, dst_base] = -seq[slot1_mask, src_base]
            mirrored[slot1_mask, dst_base + 1] = seq[slot1_mask, src_base + 1]
            mirrored[slot1_mask, dst_base + 2] = seq[slot1_mask, src_base + 2]
        mirrored[slot1_mask, 63] = np.float32(1.0)

        mirrored[slot1_mask, 128] = -seq[slot1_mask, 134]
        mirrored[slot1_mask, 129:131] = seq[slot1_mask, 135:137]
        mirrored[slot1_mask, 131] = -seq[slot1_mask, 137]
        mirrored[slot1_mask, 132:134] = seq[slot1_mask, 138:140]

    return mirrored
