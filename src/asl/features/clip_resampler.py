"""Uniform fixed-length clip resampling for variable-duration isolated ASL signs."""

from typing import Tuple
import numpy as np

from asl.features.normalization import FEATURE_VECTOR_SIZE
from asl.features.trajectory import ANCHORS_DIM

WLASL_SEQUENCE_LENGTH: int = 32


def resample_clip_to_fixed_length(
    frames_128: np.ndarray,
    anchors_8: np.ndarray,
    target_length: int = WLASL_SEQUENCE_LENGTH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Uniformly resample a variable-length (N, 128) + (N, 8) clip to fixed (target_length, 128)
    and (target_length, 8) float32 arrays via nearest-frame indexing so binary hand presence
    flags (indices 63 and 127) are preserved verbatim without fractional interpolation.
    """
    frames = np.asarray(frames_128, dtype=np.float32)
    anchors = np.asarray(anchors_8, dtype=np.float32)

    if frames.ndim != 2 or frames.shape[1] != FEATURE_VECTOR_SIZE:
        raise ValueError(
            f"frames_128 must have shape (N, {FEATURE_VECTOR_SIZE}), got {frames.shape}"
        )
    num_frames = frames.shape[0]
    if num_frames < 1:
        raise ValueError("frames_128 must contain at least 1 frame")
    if anchors.ndim != 2 or anchors.shape != (num_frames, ANCHORS_DIM):
        raise ValueError(
            f"anchors_8 must have shape ({num_frames}, {ANCHORS_DIM}), got {anchors.shape}"
        )
    if target_length < 2:
        raise ValueError(f"target_length must be >= 2, got {target_length}")
    if not np.all(np.isfinite(frames)) or not np.all(np.isfinite(anchors)):
        raise ValueError("frames_128 and anchors_8 must contain only finite float values")

    if num_frames == 1:
        indices = np.zeros(target_length, dtype=np.int64)
    else:
        indices = np.array(
            [int(round(k * (num_frames - 1) / (target_length - 1))) for k in range(target_length)],
            dtype=np.int64,
        )

    out_frames = np.ascontiguousarray(frames[indices], dtype=np.float32)
    out_anchors = np.ascontiguousarray(anchors[indices], dtype=np.float32)
    return out_frames, out_anchors
