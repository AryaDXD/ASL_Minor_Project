"""Unit tests for T=32 uniform clip resampling and finiteness validation."""

import subprocess
import sys
import numpy as np
import pytest

from asl.features import (
    ANCHORS_DIM,
    WLASL_SEQUENCE_LENGTH,
    build_trajectory_tensor,
    resample_clip_to_fixed_length,
)
from asl.features.normalization import FEATURE_VECTOR_SIZE


def _make_clip(num_frames: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    frames = rng.uniform(-1.0, 1.0, size=(num_frames, FEATURE_VECTOR_SIZE)).astype(np.float32)
    # Force strictly binary presence flags at indices 63 and 127
    frames[:, 63] = rng.choice([0.0, 1.0], size=num_frames).astype(np.float32)
    frames[:, 127] = rng.choice([0.0, 1.0], size=num_frames).astype(np.float32)

    anchors = rng.uniform(0.05, 0.95, size=(num_frames, ANCHORS_DIM)).astype(np.float32)
    return frames, anchors


def test_clip_resampler_constant():
    assert WLASL_SEQUENCE_LENGTH == 32


@pytest.mark.parametrize("num_frames", [1, 6, 32, 60, 120])
def test_resample_clip_to_fixed_length_exact_nearest_frame_and_binary_flags(num_frames: int):
    frames, anchors = _make_clip(num_frames, seed=100 + num_frames)

    out_frames, out_anchors = resample_clip_to_fixed_length(frames, anchors)

    assert out_frames.dtype == np.float32
    assert out_anchors.dtype == np.float32
    assert out_frames.shape == (WLASL_SEQUENCE_LENGTH, FEATURE_VECTOR_SIZE)
    assert out_anchors.shape == (WLASL_SEQUENCE_LENGTH, ANCHORS_DIM)

    # Verify exact nearest-frame indexing: idx = round(k * (N - 1) / (T - 1))
    expected_indices = [
        0 if num_frames == 1 else int(round(k * (num_frames - 1) / (WLASL_SEQUENCE_LENGTH - 1)))
        for k in range(WLASL_SEQUENCE_LENGTH)
    ]
    np.testing.assert_array_equal(out_frames, frames[expected_indices])
    np.testing.assert_array_equal(out_anchors, anchors[expected_indices])

    # Presence flags at indices 63 and 127 must remain strictly binary 0.0 / 1.0
    assert set(np.unique(out_frames[:, 63]).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(out_frames[:, 127]).tolist()).issubset({0.0, 1.0})


def test_resample_clip_feeds_build_trajectory_tensor():
    frames, anchors = _make_clip(45, seed=99)
    out_frames, out_anchors = resample_clip_to_fixed_length(frames, anchors)
    traj = build_trajectory_tensor(out_frames, out_anchors)
    assert traj.dtype == np.float32
    assert traj.shape == (WLASL_SEQUENCE_LENGTH, 140)
    assert np.all(np.isfinite(traj))


def test_resample_clip_rejects_invalid_shapes_and_non_finite():
    valid_f, valid_a = _make_clip(10)

    # Empty clip (N == 0)
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(
            np.zeros((0, 128), dtype=np.float32),
            np.zeros((0, 8), dtype=np.float32),
        )

    # Mismatched frame count
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(valid_f, valid_a[:9])

    # Wrong feature dimensions
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(np.zeros((10, 64), dtype=np.float32), valid_a)
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(valid_f, np.zeros((10, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(np.zeros((128,), dtype=np.float32), valid_a)

    # Invalid target_length
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(valid_f, valid_a, target_length=1)

    # Non-finite NaN / Inf in frames or anchors
    nan_f = valid_f.copy()
    nan_f[3, 12] = np.nan
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(nan_f, valid_a)

    inf_a = valid_a.copy()
    inf_a[5, 2] = np.inf
    with pytest.raises(ValueError):
        resample_clip_to_fixed_length(valid_f, inf_a)


def test_clip_resampler_validation_survives_python_o():
    code = (
        "import numpy as np\n"
        "from asl.features import resample_clip_to_fixed_length\n"
        "f = np.zeros((4, 128), dtype=np.float32)\n"
        "f[0, 0] = np.nan\n"
        "a = np.zeros((4, 8), dtype=np.float32)\n"
        "try:\n"
        "    resample_clip_to_fixed_length(f, a)\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"python -O failed: {proc.stderr}"
