#!/usr/bin/env python3
"""
scripts/prepare_dynamic_data.py
Leak-free dynamic J/Z synthetic trajectory bootstrap and recorded webcam-clip merger.

Reads Phase 2 source handshapes from data/features/alphabet_{train,val,test}.npz strictly
within each existing partition BEFORE synthesis/augmentation, generates realistic (24, 140)
trajectories for 'J', 'Z', and hard 'Non-Dynamic' negatives (static I/D holds, lateral
double-letter bounces, aborted prefixes, inter-letter transitions, and idle), optionally
merges recorded landmark clips from data/raw/dynamic_letters/*.npz using group-aware
signer_id/take_id splitting prior to augmentation, and persists dynamic_{train,val,test}.npz.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from asl.features.normalization import FEATURE_VECTOR_SIZE, FLOATS_PER_COORDINATE, POINTS_PER_HAND
from asl.features.trajectory import (
    ANCHORS_DIM,
    TRAJECTORY_FEATURE_DIM,
    TRAJECTORY_WINDOW_SIZE,
    build_trajectory_tensor,
    mirror_sequence,
)
from asl.models.dynamic_jz import DYNAMIC_CLASSES

NEGATIVE_SUBTYPES: Tuple[str, ...] = (
    "static_hold",
    "lateral_bounce",
    "partial_j",
    "partial_z",
    "transition",
    "idle",
)


def _active_slots(frame_128: np.ndarray) -> List[Tuple[int, int, int]]:
    """Return (hand_offset, flag_index, anchor_offset) for present hand slots."""
    slots: List[Tuple[int, int, int]] = []
    if float(frame_128[63]) == 1.0:
        slots.append((0, 63, 0))
    if float(frame_128[127]) == 1.0:
        slots.append((64, 127, 4))
    return slots


def _validate_base_frame(frame_128: np.ndarray, require_active: bool = True) -> np.ndarray:
    """Validate 128-float base frame shape, finiteness, and optional hand presence."""
    arr = np.asarray(frame_128, dtype=np.float32)
    if arr.shape != (FEATURE_VECTOR_SIZE,):
        raise ValueError(f"Expected 128-float frame, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Base frame contains non-finite values")
    if require_active and not _active_slots(arr):
        raise ValueError("Base frame must have at least one active hand slot (63 or 127)")
    return arr


def _perturb_hand_frame(
    base_128: np.ndarray,
    rng: np.random.RandomState,
    jitter_std: float = 0.01,
    rot_xz_rad: float = 0.0,
    rot_xy_rad: float = 0.0,
    pinky_sweep: float = 0.0,
) -> np.ndarray:
    """
    Create a subtly articulated/perturbed copy of a 128-float frame while preserving
    wrist origin P0=(0,0,0) and binary presence flags.
    """
    out = base_128.copy()
    cos_xz, sin_xz = float(np.cos(rot_xz_rad)), float(np.sin(rot_xz_rad))
    cos_xy, sin_xy = float(np.cos(rot_xy_rad)), float(np.sin(rot_xy_rad))

    for hand_off, flag_idx, _ in _active_slots(base_128):
        pts = out[hand_off : hand_off + POINTS_PER_HAND * FLOATS_PER_COORDINATE].reshape(
            POINTS_PER_HAND, FLOATS_PER_COORDINATE
        )
        if rot_xz_rad != 0.0:
            x_old = pts[:, 0].copy()
            z_old = pts[:, 2].copy()
            pts[:, 0] = x_old * cos_xz + z_old * sin_xz
            pts[:, 2] = -x_old * sin_xz + z_old * cos_xz

        if rot_xy_rad != 0.0:
            x_old = pts[:, 0].copy()
            y_old = pts[:, 1].copy()
            pts[:, 0] = x_old * cos_xy - y_old * sin_xy
            pts[:, 1] = x_old * sin_xy + y_old * cos_xy

        if pinky_sweep != 0.0:
            # Subtle pronation/hook sweep on pinky joints (landmarks 17..20)
            weights = np.array([0.2, 0.45, 0.75, 1.0], dtype=np.float32)
            pts[17:21, 0] += pinky_sweep * weights
            pts[17:21, 1] += 0.25 * abs(pinky_sweep) * weights

        if jitter_std > 0.0:
            pts[1:] += rng.normal(0.0, jitter_std, size=(POINTS_PER_HAND - 1, 3)).astype(np.float32)

        # Keep P0 strictly at origin and presence flag exact
        pts[0] = 0.0
        out[hand_off : hand_off + POINTS_PER_HAND * FLOATS_PER_COORDINATE] = pts.reshape(-1)
        out[flag_idx] = np.float32(1.0)

    return out


def _assemble_trajectory(
    frames_128: np.ndarray,
    offsets_palm: np.ndarray,
    rng: np.random.RandomState,
    scale_mod_amp: float = 0.06,
) -> np.ndarray:
    """
    Convert (T, 128) frames and (T, 3) palm-normalized wrist offsets into (T, 140)
    trajectory tensor via build_trajectory_tensor.
    """
    num_frames = frames_128.shape[0]
    anchors_8 = np.zeros((num_frames, ANCHORS_DIM), dtype=np.float32)

    origin = np.array(
        [
            rng.uniform(0.22, 0.78),
            rng.uniform(0.22, 0.78),
            rng.uniform(-0.04, 0.04),
        ],
        dtype=np.float32,
    )
    base_palm = float(rng.uniform(0.08, 0.24))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    t_norm = np.linspace(0.0, np.pi, num_frames, dtype=np.float32)
    palm_series = base_palm * (1.0 + scale_mod_amp * np.sin(t_norm + phase)).astype(np.float32)
    palm_series = np.maximum(palm_series, np.float32(0.04))

    positions = origin[None, :] + offsets_palm.astype(np.float32) * base_palm

    for flag_idx, anchor_off in ((63, 0), (127, 4)):
        present = frames_128[:, flag_idx] == 1.0
        if np.any(present):
            anchors_8[present, anchor_off : anchor_off + 3] = positions[present]
            anchors_8[present, anchor_off + 3] = palm_series[present]

    return build_trajectory_tensor(frames_128, anchors_8)


def _stroke_progress_curve(
    window_size: int,
    active_len: int,
    onset_pad: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Generate monotonic [0, 1] stroke progress over T frames with onset/post padding."""
    u = np.zeros(window_size, dtype=np.float32)
    active_len = max(2, min(active_len, window_size))
    onset_pad = max(0, min(onset_pad, window_size - active_len))
    end_idx = onset_pad + active_len

    linear = np.linspace(0.0, 1.0, active_len, dtype=np.float32)
    # Mild speed warp (slightly slower at ends, faster mid-stroke)
    warp = float(rng.uniform(-0.18, 0.18))
    curved = np.clip(linear + warp * np.sin(np.pi * linear), 0.0, 1.0).astype(np.float32)
    curved[0] = 0.0
    curved[-1] = 1.0

    u[onset_pad:end_idx] = curved
    if end_idx < window_size:
        u[end_idx:] = 1.0
    return u


def _j_offsets_for_progress(
    u_curve: np.ndarray,
    direction: int,
    amp_x: float,
    amp_y: float,
    hook_u: float,
    z_amp: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Compute (T, 3) palm-normalized offsets tracing a downward-then-curved ASL 'J'."""
    t_len = len(u_curve)
    offsets = np.zeros((t_len, 3), dtype=np.float32)

    for t, u in enumerate(u_curve):
        uf = float(u)
        if uf <= hook_u:
            s = uf / max(hook_u, 1e-4)
            dy = amp_y * (0.85 * s)
            dx = direction * amp_x * 0.06 * (s * s)
        else:
            r = (uf - hook_u) / max(1.0 - hook_u, 1e-4)
            dy = amp_y * (0.85 + 0.22 * float(np.sin(np.pi * r)) - 0.18 * (r ** 1.5))
            dx = direction * amp_x * (0.06 + 0.94 * float(np.sin(0.5 * np.pi * r)))
        dz = z_amp * float(np.sin(np.pi * uf))
        offsets[t] = (dx, dy, dz)

    offsets += rng.normal(0.0, 0.012, size=offsets.shape).astype(np.float32)
    return offsets


def _z_offsets_for_progress(
    u_curve: np.ndarray,
    direction: int,
    amp_x: float,
    amp_y: float,
    u1: float,
    u2: float,
    y_tilt_1: float,
    y_tilt_3: float,
    x_left_factor: float,
    x_end_factor: float,
    z_amp: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Compute (T, 3) palm-normalized offsets tracing a three-segment ASL 'Z' zigzag."""
    t_len = len(u_curve)
    offsets = np.zeros((t_len, 3), dtype=np.float32)
    x_right = direction * amp_x
    x_left = direction * amp_x * x_left_factor
    x_end = direction * amp_x * x_end_factor

    for t, u in enumerate(u_curve):
        uf = float(u)
        if uf <= u1:
            s = uf / max(u1, 1e-4)
            dx = x_right * s
            dy = y_tilt_1 * s
        elif uf <= u2:
            s = (uf - u1) / max(u2 - u1, 1e-4)
            dx = x_right + (x_left - x_right) * s
            dy = y_tilt_1 + (amp_y - y_tilt_1) * s
        else:
            s = (uf - u2) / max(1.0 - u2, 1e-4)
            dx = x_left + (x_end - x_left) * s
            dy = amp_y + y_tilt_3 * s
        dz = z_amp * float(np.sin(np.pi * uf))
        offsets[t] = (dx, dy, dz)

    offsets += rng.normal(0.0, 0.012, size=offsets.shape).astype(np.float32)
    return offsets


def synthesize_j_trajectory(
    base_frame_128: np.ndarray,
    rng: np.random.RandomState,
    window_size: int = TRAJECTORY_WINDOW_SIZE,
    x_direction: Optional[int] = None,
) -> np.ndarray:
    """
    Synthesize a (window_size, 140) float32 dynamic 'J' trajectory from an active 'I' pose.
    Combines downward stem + curved hook wrist motion with subtle forearm pronation/pinky sweep.
    """
    base = _validate_base_frame(base_frame_128, require_active=True)

    active_len = int(rng.randint(10, min(23, window_size + 1)))
    max_post = min(4, window_size - active_len)
    post_pad = int(rng.randint(0, max_post + 1)) if max_post > 0 else 0
    onset_pad = window_size - active_len - post_pad

    direction = int(x_direction) if x_direction is not None else int(rng.choice([-1, 1]))
    amp_x = float(rng.uniform(0.55, 1.65))
    amp_y = float(rng.uniform(0.80, 2.20))
    hook_u = float(rng.uniform(0.45, 0.62))
    z_amp = float(rng.uniform(-0.18, 0.18))

    u_curve = _stroke_progress_curve(window_size, active_len, onset_pad, rng)
    offsets = _j_offsets_for_progress(u_curve, direction, amp_x, amp_y, hook_u, z_amp, rng)

    max_pronation = direction * float(rng.uniform(0.15, 0.45))
    max_tilt = direction * float(rng.uniform(0.05, 0.18))
    max_sweep = direction * float(rng.uniform(0.04, 0.10))

    frames = np.zeros((window_size, FEATURE_VECTOR_SIZE), dtype=np.float32)
    for t in range(window_size):
        uf = float(u_curve[t])
        tilt_prog = max(0.0, (uf - 0.35) / 0.65)
        frames[t] = _perturb_hand_frame(
            base,
            rng,
            jitter_std=0.008,
            rot_xz_rad=max_pronation * uf,
            rot_xy_rad=max_tilt * tilt_prog,
            pinky_sweep=max_sweep * tilt_prog,
        )

    return _assemble_trajectory(frames, offsets, rng)


def synthesize_z_trajectory(
    base_frame_128: np.ndarray,
    rng: np.random.RandomState,
    window_size: int = TRAJECTORY_WINDOW_SIZE,
    x_direction: Optional[int] = None,
) -> np.ndarray:
    """
    Synthesize a (window_size, 140) float32 dynamic 'Z' trajectory from an active 'D' pose.
    Traces a three-segment horizontal -> diagonal-down -> horizontal zigzag with varied speed/scale.
    """
    base = _validate_base_frame(base_frame_128, require_active=True)

    active_len = int(rng.randint(10, min(23, window_size + 1)))
    max_post = min(4, window_size - active_len)
    post_pad = int(rng.randint(0, max_post + 1)) if max_post > 0 else 0
    onset_pad = window_size - active_len - post_pad

    direction = int(x_direction) if x_direction is not None else int(rng.choice([-1, 1]))
    amp_x = float(rng.uniform(0.80, 2.20))
    amp_y = float(rng.uniform(0.75, 1.85))
    u1 = float(rng.uniform(0.26, 0.36))
    u2 = float(rng.uniform(0.62, 0.74))
    y_tilt_1 = float(rng.uniform(-0.08, 0.08))
    y_tilt_3 = float(rng.uniform(-0.08, 0.08))
    x_left_factor = float(rng.uniform(-0.15, 0.12))
    x_end_factor = float(rng.uniform(0.85, 1.15))
    z_amp = float(rng.uniform(-0.16, 0.16))

    u_curve = _stroke_progress_curve(window_size, active_len, onset_pad, rng)
    offsets = _z_offsets_for_progress(
        u_curve,
        direction,
        amp_x,
        amp_y,
        u1,
        u2,
        y_tilt_1,
        y_tilt_3,
        x_left_factor,
        x_end_factor,
        z_amp,
        rng,
    )

    max_tilt = direction * float(rng.uniform(0.03, 0.12))
    frames = np.zeros((window_size, FEATURE_VECTOR_SIZE), dtype=np.float32)
    for t in range(window_size):
        uf = float(u_curve[t])
        frames[t] = _perturb_hand_frame(
            base,
            rng,
            jitter_std=0.010,
            rot_xz_rad=float(rng.uniform(-0.06, 0.06)) * uf,
            rot_xy_rad=max_tilt * float(np.sin(np.pi * uf)),
        )

    return _assemble_trajectory(frames, offsets, rng)


def synthesize_negative_trajectory(
    base_frame_128: np.ndarray,
    rng: np.random.RandomState,
    neg_type: Optional[str] = None,
    secondary_frame_128: Optional[np.ndarray] = None,
    window_size: int = TRAJECTORY_WINDOW_SIZE,
) -> np.ndarray:
    """
    Synthesize a (window_size, 140) float32 Non-Dynamic hard-negative sequence:
    - 'static_hold': stationary hold with tremor jitter and micro-drift
    - 'lateral_bounce': horizontal double-letter slide/bounce (protects II / DD)
    - 'partial_j': aborted < 40% 'J' stroke prefix without hook
    - 'partial_z': aborted < 40% 'Z' stroke prefix (single top bar only)
    - 'transition': inter-letter interpolation between two static poses
    - 'idle': empty 'nothing' frames or hand entry into static pose
    """
    chosen_type = neg_type or str(rng.choice(NEGATIVE_SUBTYPES))
    if chosen_type not in NEGATIVE_SUBTYPES:
        raise ValueError(f"Unknown neg_type {chosen_type!r}; expected one of {NEGATIVE_SUBTYPES}")

    if chosen_type == "idle":
        frames = np.zeros((window_size, FEATURE_VECTOR_SIZE), dtype=np.float32)
        offsets = np.zeros((window_size, 3), dtype=np.float32)
        if bool(_active_slots(base_frame_128)) and rng.rand() < 0.4:
            base = _validate_base_frame(base_frame_128, require_active=True)
            entry_t = int(rng.randint(max(2, window_size // 2), window_size))
            for t in range(entry_t, window_size):
                frames[t] = _perturb_hand_frame(base, rng, jitter_std=0.008)
                offsets[t, 1] = -0.15 * float(window_size - t) / max(window_size - entry_t, 1)
        return _assemble_trajectory(frames, offsets, rng, scale_mod_amp=0.02)

    base = _validate_base_frame(base_frame_128, require_active=True)
    frames = np.zeros((window_size, FEATURE_VECTOR_SIZE), dtype=np.float32)
    offsets = np.zeros((window_size, 3), dtype=np.float32)

    if chosen_type == "static_hold":
        jitter = float(rng.uniform(0.004, 0.030))
        drift = rng.uniform(-0.12, 0.12, size=3).astype(np.float32)
        t_lin = np.linspace(0.0, 1.0, window_size, dtype=np.float32)
        offsets = t_lin[:, None] * drift[None, :] + rng.normal(
            0.0, jitter, size=(window_size, 3)
        ).astype(np.float32)
        for t in range(window_size):
            frames[t] = _perturb_hand_frame(base, rng, jitter_std=0.008)

    elif chosen_type == "lateral_bounce":
        direction = int(rng.choice([-1, 1]))
        amp_x = float(rng.uniform(0.35, 1.45))
        y_wobble = float(rng.uniform(-0.10, 0.10))
        active_len = int(rng.randint(8, min(20, window_size + 1)))
        onset_pad = int(rng.randint(0, window_size - active_len + 1))
        u_curve = _stroke_progress_curve(window_size, active_len, onset_pad, rng)
        is_round_trip = bool(rng.rand() < 0.70)

        for t, u in enumerate(u_curve):
            uf = float(u)
            dx = (
                direction * amp_x * float(np.sin(np.pi * uf))
                if is_round_trip
                else direction * amp_x * uf
            )
            dy = y_wobble * float(np.sin(np.pi * uf))
            offsets[t] = (dx, dy, 0.0)
            frames[t] = _perturb_hand_frame(base, rng, jitter_std=0.008)
        offsets += rng.normal(0.0, 0.010, size=offsets.shape).astype(np.float32)

    elif chosen_type == "partial_j":
        direction = int(rng.choice([-1, 1]))
        amp_x = float(rng.uniform(0.55, 1.50))
        amp_y = float(rng.uniform(0.75, 2.00))
        hook_u = float(rng.uniform(0.48, 0.62))
        max_fraction = float(rng.uniform(0.12, 0.38))
        active_len = int(rng.randint(6, min(14, window_size + 1)))
        onset_pad = int(rng.randint(0, window_size - active_len + 1))
        u_curve = _stroke_progress_curve(window_size, active_len, onset_pad, rng) * max_fraction
        offsets = _j_offsets_for_progress(
            u_curve, direction, amp_x, amp_y, hook_u, z_amp=0.05, rng=rng
        )
        for t in range(window_size):
            frames[t] = _perturb_hand_frame(base, rng, jitter_std=0.008)

    elif chosen_type == "partial_z":
        direction = int(rng.choice([-1, 1]))
        amp_x = float(rng.uniform(0.80, 2.00))
        amp_y = float(rng.uniform(0.75, 1.80))
        u1 = float(rng.uniform(0.30, 0.38))
        u2 = float(rng.uniform(0.64, 0.74))
        max_fraction = float(rng.uniform(0.12, 0.36))
        active_len = int(rng.randint(6, min(14, window_size + 1)))
        onset_pad = int(rng.randint(0, window_size - active_len + 1))
        u_curve = _stroke_progress_curve(window_size, active_len, onset_pad, rng) * max_fraction
        offsets = _z_offsets_for_progress(
            u_curve,
            direction,
            amp_x,
            amp_y,
            u1,
            u2,
            y_tilt_1=float(rng.uniform(-0.06, 0.06)),
            y_tilt_3=0.0,
            x_left_factor=0.0,
            x_end_factor=1.0,
            z_amp=0.04,
            rng=rng,
        )
        for t in range(window_size):
            frames[t] = _perturb_hand_frame(base, rng, jitter_std=0.008)

    elif chosen_type == "transition":
        if secondary_frame_128 is not None and _active_slots(secondary_frame_128):
            target = _validate_base_frame(secondary_frame_128, require_active=True)
        else:
            target = _perturb_hand_frame(base, rng, jitter_std=0.05, rot_xz_rad=0.25)

        # Ensure matching slot mask if secondary has a different active slot
        if _active_slots(base) != _active_slots(target):
            target = _perturb_hand_frame(base, rng, jitter_std=0.05, rot_xz_rad=0.25)

        shift = rng.uniform(-0.45, 0.45, size=3).astype(np.float32)
        shift[1] = float(rng.uniform(-0.25, 0.25))
        active_len = int(rng.randint(6, min(16, window_size + 1)))
        onset_pad = int(rng.randint(0, window_size - active_len + 1))
        u_curve = _stroke_progress_curve(window_size, active_len, onset_pad, rng)
        offsets = u_curve[:, None] * shift[None, :] + rng.normal(
            0.0, 0.01, size=(window_size, 3)
        ).astype(np.float32)

        for t, alpha in enumerate(u_curve):
            blend = (1.0 - float(alpha)) * base + float(alpha) * target
            for hand_off, flag_idx, _ in _active_slots(base):
                blend[hand_off : hand_off + 3] = 0.0
                blend[flag_idx] = np.float32(1.0)
            frames[t] = _perturb_hand_frame(blend, rng, jitter_std=0.006)

    return _assemble_trajectory(frames, offsets, rng)


def _pad_or_window_clip(
    frames_128: np.ndarray,
    anchors_8: np.ndarray,
    window_size: int = TRAJECTORY_WINDOW_SIZE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Convert a recorded (T, 128), (T, 8) clip into one or more fixed-length (window_size, ...)
    pairs matching TrajectoryRingBuffer left-padding for T < window_size.
    """
    num_frames = frames_128.shape[0]
    if num_frames < window_size:
        pad_count = window_size - num_frames
        pad_f = np.repeat(frames_128[:1], pad_count, axis=0)
        pad_a = np.repeat(anchors_8[:1], pad_count, axis=0)
        return [(np.concatenate([pad_f, frames_128], axis=0), np.concatenate([pad_a, anchors_8], axis=0))]
    if num_frames == window_size:
        return [(frames_128, anchors_8)]

    stride = max(1, (num_frames - window_size) // 2)
    windows = []
    for start in range(0, num_frames - window_size + 1, stride):
        windows.append((frames_128[start : start + window_size], anchors_8[start : start + window_size]))
    if (num_frames - window_size) % stride != 0:
        windows.append((frames_128[-window_size:], anchors_8[-window_size:]))
    return windows


def _load_recorded_clips(recorded_dir: Path) -> List[Dict[str, object]]:
    """Load and validate optional recorded webcam landmark clips with allow_pickle=False."""
    if not recorded_dir.exists():
        return []

    clips: List[Dict[str, object]] = []
    label_to_idx = {name: idx for idx, name in enumerate(DYNAMIC_CLASSES)}

    for clip_path in sorted(recorded_dir.glob("*.npz")):
        with np.load(clip_path, allow_pickle=False) as loaded:
            required = {"frames_128", "anchors_8", "label", "signer_id", "take_id"}
            if not required.issubset(set(loaded.files)):
                raise ValueError(f"Recorded clip {clip_path} missing required keys {required}")

            frames = np.asarray(loaded["frames_128"], dtype=np.float32)
            anchors = np.asarray(loaded["anchors_8"], dtype=np.float32)
            label = str(loaded["label"].item() if loaded["label"].ndim == 0 else loaded["label"])
            signer_id = str(
                loaded["signer_id"].item() if loaded["signer_id"].ndim == 0 else loaded["signer_id"]
            )
            take_id = str(
                loaded["take_id"].item() if loaded["take_id"].ndim == 0 else loaded["take_id"]
            )

        if label not in label_to_idx:
            raise ValueError(f"Recorded clip {clip_path} has invalid label {label!r}")
        if frames.ndim != 2 or frames.shape[0] < 1 or frames.shape[1] != FEATURE_VECTOR_SIZE:
            raise ValueError(f"Recorded clip {clip_path} invalid frames shape {frames.shape}")
        if anchors.shape != (frames.shape[0], ANCHORS_DIM):
            raise ValueError(f"Recorded clip {clip_path} invalid anchors shape {anchors.shape}")
        if not np.all(np.isfinite(frames)) or not np.all(np.isfinite(anchors)):
            raise ValueError(f"Recorded clip {clip_path} contains non-finite landmark values")

        clips.append(
            {
                "frames_128": frames,
                "anchors_8": anchors,
                "label_idx": label_to_idx[label],
                "label": label,
                "signer_id": signer_id,
                "take_id": take_id,
                "path": str(clip_path),
            }
        )

    return clips


def _split_recorded_clips_by_group(
    clips: List[Dict[str, object]],
    seed: int = 42,
) -> Dict[str, List[Dict[str, object]]]:
    """
    Partition recorded clips cleanly BEFORE any augmentation using GroupShuffleSplit.
    Uses signer_id when >= 3 distinct signers are present, otherwise falls back to
    (signer_id, take_id) groups so takes never leak across train/val/test.
    """
    splits: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    if not clips:
        return splits

    signers = {str(c["signer_id"]) for c in clips}
    if len(signers) >= 3:
        groups = np.array([str(c["signer_id"]) for c in clips])
    else:
        groups = np.array([f"{c['signer_id']}::{c['take_id']}" for c in clips])

    unique_groups = np.unique(groups)
    indices = np.arange(len(clips))

    if len(unique_groups) == 1:
        splits["train"] = list(clips)
        return splits
    if len(unique_groups) == 2:
        g0 = unique_groups[0]
        splits["train"] = [c for c, g in zip(clips, groups) if g == g0]
        splits["test"] = [c for c, g in zip(clips, groups) if g != g0]
        return splits

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss_outer.split(indices, groups=groups))
    splits["train"] = [clips[i] for i in train_idx]

    temp_groups = groups[temp_idx]
    if len(np.unique(temp_groups)) < 2:
        splits["val"] = [clips[i] for i in temp_idx]
        return splits

    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(gss_inner.split(temp_idx, groups=temp_groups))
    splits["val"] = [clips[temp_idx[i]] for i in val_rel]
    splits["test"] = [clips[temp_idx[i]] for i in test_rel]
    return splits


def _augment_recorded_partition(
    clips: List[Dict[str, object]],
    rng: np.random.RandomState,
    window_size: int = TRAJECTORY_WINDOW_SIZE,
) -> Tuple[List[np.ndarray], List[int], List[str]]:
    """Build (24, 140) clips + intra-partition mirrored/jittered twins for recorded takes."""
    seqs: List[np.ndarray] = []
    labels: List[int] = []
    tags: List[str] = []

    for clip in clips:
        frames_128 = clip["frames_128"]  # type: ignore[assignment]
        anchors_8 = clip["anchors_8"]  # type: ignore[assignment]
        label_idx = int(clip["label_idx"])  # type: ignore[arg-type]

        for win_f, win_a in _pad_or_window_clip(frames_128, anchors_8, window_size):
            seq = build_trajectory_tensor(win_f, win_a)
            seqs.append(seq)
            labels.append(label_idx)
            tags.append("recorded")

            mirrored = mirror_sequence(seq)
            seqs.append(mirrored)
            labels.append(label_idx)
            tags.append("recorded")

            # Small coordinate noise twin within same partition
            noisy_a = win_a.copy()
            for flag_idx, anchor_off in ((63, 0), (127, 4)):
                present = win_f[:, flag_idx] == 1.0
                if np.any(present):
                    noisy_a[present, anchor_off : anchor_off + 3] += rng.normal(
                        0.0, 0.003, size=(int(np.sum(present)), 3)
                    ).astype(np.float32)
            seqs.append(build_trajectory_tensor(win_f, noisy_a))
            labels.append(label_idx)
            tags.append("recorded")

    return seqs, labels, tags


def _load_alphabet_partition(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load Phase 2 alphabet partition strictly with allow_pickle=False (T-03-05)."""
    if not npz_path.exists():
        raise FileNotFoundError(f"Phase 2 feature archive not found at {npz_path}")

    with np.load(npz_path, allow_pickle=False) as loaded:
        features = np.asarray(loaded["features"], dtype=np.float32)
        labels = np.asarray(loaded["labels"], dtype=np.int64)
        classes = [str(c) for c in loaded["classes"]]

    if features.ndim != 2 or features.shape[1] != FEATURE_VECTOR_SIZE:
        raise ValueError(f"Expected (N, {FEATURE_VECTOR_SIZE}) features in {npz_path}, got {features.shape}")
    if not np.all(np.isfinite(features)):
        raise ValueError(f"Non-finite feature values found in {npz_path}")
    return features, labels, classes


def _synthesize_partition(
    split_name: str,
    features: np.ndarray,
    labels: np.ndarray,
    source_classes: List[str],
    recorded_clips: List[Dict[str, object]],
    j_per_source: int,
    z_per_source: int,
    neg_count: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize and augment one partition completely isolated from all other splits."""
    rng = np.random.RandomState(seed)

    def _pool_for(class_name: str) -> np.ndarray:
        if class_name not in source_classes:
            return np.empty((0, FEATURE_VECTOR_SIZE), dtype=np.float32)
        idx = source_classes.index(class_name)
        mask = labels == idx
        return features[mask]

    i_pool = _pool_for("I")
    d_pool = _pool_for("D")
    idle_pool = _pool_for("nothing")
    active_mask = (features[:, 63] == 1.0) | (features[:, 127] == 1.0)
    active_pool = features[active_mask]

    if len(i_pool) == 0 or len(d_pool) == 0:
        raise ValueError(
            f"Partition '{split_name}' must contain both 'I' ({len(i_pool)}) and 'D' ({len(d_pool)}) samples"
        )

    other_mask = active_mask.copy()
    for special in ("I", "D", "nothing"):
        if special in source_classes:
            other_mask &= labels != source_classes.index(special)
    other_pool = features[other_mask]
    if len(other_pool) == 0:
        other_pool = active_pool

    j_idx = DYNAMIC_CLASSES.index("J")
    z_idx = DYNAMIC_CLASSES.index("Z")
    neg_idx = DYNAMIC_CLASSES.index("Non-Dynamic")

    seqs: List[np.ndarray] = []
    out_labels: List[int] = []
    tags: List[str] = []

    # 1. Dynamic J from real 'I' source frames in THIS split only
    for frame in i_pool:
        for rep in range(j_per_source):
            direction = 1 if (rep % 2 == 0) else -1
            seq = synthesize_j_trajectory(frame, rng, x_direction=direction)
            seqs.append(seq)
            out_labels.append(j_idx)
            tags.append("J")

    # Add intra-partition mirror_sequence twins for handedness/selfie coverage
    j_mirror_samples = min(len(i_pool), max(1, len(i_pool) // 2))
    for k in range(j_mirror_samples):
        seqs.append(mirror_sequence(seqs[k * j_per_source]))
        out_labels.append(j_idx)
        tags.append("J")

    z_start = len(seqs)
    # 2. Dynamic Z from real 'D' source frames in THIS split only
    for frame in d_pool:
        for rep in range(z_per_source):
            direction = 1 if (rep % 2 == 0) else -1
            seq = synthesize_z_trajectory(frame, rng, x_direction=direction)
            seqs.append(seq)
            out_labels.append(z_idx)
            tags.append("Z")

    z_mirror_samples = min(len(d_pool), max(1, len(d_pool) // 2))
    for k in range(z_mirror_samples):
        seqs.append(mirror_sequence(seqs[z_start + k * z_per_source]))
        out_labels.append(z_idx)
        tags.append("Z")

    # 3. Hard Non-Dynamic negatives strictly from THIS split's frames
    # Proportions: 18% static_i_hold, 18% static_d_hold, 18% lateral_i_bounce,
    # 18% lateral_d_bounce, 9% partial_j, 9% partial_z, 6% transition, 4% other/idle
    buckets = [
        ("static_i_hold", int(round(neg_count * 0.18))),
        ("static_d_hold", int(round(neg_count * 0.18))),
        ("lateral_i_bounce", int(round(neg_count * 0.18))),
        ("lateral_d_bounce", int(round(neg_count * 0.18))),
        ("partial_j", int(round(neg_count * 0.09))),
        ("partial_z", int(round(neg_count * 0.09))),
        ("transition", int(round(neg_count * 0.06))),
        ("other_or_idle", max(1, neg_count - int(round(neg_count * 0.96)))),
    ]

    for tag_name, count in buckets:
        for _ in range(count):
            if tag_name == "static_i_hold":
                base = i_pool[int(rng.randint(len(i_pool)))]
                seq = synthesize_negative_trajectory(base, rng, neg_type="static_hold")
            elif tag_name == "static_d_hold":
                base = d_pool[int(rng.randint(len(d_pool)))]
                seq = synthesize_negative_trajectory(base, rng, neg_type="static_hold")
            elif tag_name == "lateral_i_bounce":
                base = i_pool[int(rng.randint(len(i_pool)))]
                seq = synthesize_negative_trajectory(base, rng, neg_type="lateral_bounce")
            elif tag_name == "lateral_d_bounce":
                base = d_pool[int(rng.randint(len(d_pool)))]
                seq = synthesize_negative_trajectory(base, rng, neg_type="lateral_bounce")
            elif tag_name == "partial_j":
                base = i_pool[int(rng.randint(len(i_pool)))]
                seq = synthesize_negative_trajectory(base, rng, neg_type="partial_j")
            elif tag_name == "partial_z":
                base = d_pool[int(rng.randint(len(d_pool)))]
                seq = synthesize_negative_trajectory(base, rng, neg_type="partial_z")
            elif tag_name == "transition":
                base = active_pool[int(rng.randint(len(active_pool)))]
                sec = other_pool[int(rng.randint(len(other_pool)))]
                seq = synthesize_negative_trajectory(
                    base, rng, neg_type="transition", secondary_frame_128=sec
                )
            else:
                if len(idle_pool) > 0 and rng.rand() < 0.45:
                    base = active_pool[int(rng.randint(len(active_pool)))]
                    seq = synthesize_negative_trajectory(base, rng, neg_type="idle")
                else:
                    base = other_pool[int(rng.randint(len(other_pool)))]
                    sub = "lateral_bounce" if rng.rand() < 0.35 else "static_hold"
                    seq = synthesize_negative_trajectory(base, rng, neg_type=sub)

            seqs.append(seq)
            out_labels.append(neg_idx)
            tags.append(tag_name)

    # 4. Merge recorded clips belonging exclusively to THIS split
    rec_seqs, rec_labels, rec_tags = _augment_recorded_partition(recorded_clips, rng)
    seqs.extend(rec_seqs)
    out_labels.extend(rec_labels)
    tags.extend(rec_tags)

    x_arr = np.stack(seqs, axis=0).astype(np.float32)
    y_arr = np.asarray(out_labels, dtype=np.int64)
    tag_arr = np.asarray(tags, dtype="<U24")

    perm = rng.permutation(len(x_arr))
    return x_arr[perm], y_arr[perm], tag_arr[perm]


def prepare_dynamic_datasets(
    features_dir: Path = Path("data/features"),
    recorded_dir: Path = Path("data/raw/dynamic_letters"),
    output_dir: Optional[Path] = None,
    j_per_source: int = 3,
    z_per_source: int = 3,
    neg_ratio: float = 1.4,
    seed: int = 42,
) -> Dict[str, Tuple[int, int, int]]:
    """
    Build leak-free dynamic_{train,val,test}.npz from Phase 2 alphabet splits and optional
    recorded webcam landmark clips.
    Returns per-split counts {split: (total, J_count, Z_count)}.
    """
    out_dir = Path(output_dir) if output_dir is not None else Path(features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recorded_clips = _load_recorded_clips(Path(recorded_dir))
    recorded_by_split = _split_recorded_clips_by_group(recorded_clips, seed=seed)

    classes_arr = np.array(DYNAMIC_CLASSES)
    summary: Dict[str, Tuple[int, int, int]] = {}
    split_seeds = {"train": seed, "val": seed + 101, "test": seed + 202}

    print(f"Preparing dynamic J/Z datasets from {features_dir} -> {out_dir}...")
    if recorded_clips:
        print(
            f"Found {len(recorded_clips)} recorded webcam clips in {recorded_dir} "
            f"(split train={len(recorded_by_split['train'])}, "
            f"val={len(recorded_by_split['val'])}, test={len(recorded_by_split['test'])})"
        )
    else:
        print(f"No recorded clips found in {recorded_dir}; using synthetic bootstrap from real I/D poses.")

    for split_name in ("train", "val", "test"):
        src_x, src_y, src_classes = _load_alphabet_partition(
            Path(features_dir) / f"alphabet_{split_name}.npz"
        )
        i_count = int(np.sum(src_y == src_classes.index("I"))) if "I" in src_classes else 0
        d_count = int(np.sum(src_y == src_classes.index("D"))) if "D" in src_classes else 0
        est_pos = max(1, (i_count * j_per_source + d_count * z_per_source) // 2)
        neg_count = max(16, int(round(est_pos * neg_ratio)))

        dyn_x, dyn_y, dyn_tags = _synthesize_partition(
            split_name=split_name,
            features=src_x,
            labels=src_y,
            source_classes=src_classes,
            recorded_clips=recorded_by_split[split_name],
            j_per_source=j_per_source,
            z_per_source=z_per_source,
            neg_count=neg_count,
            seed=split_seeds[split_name],
        )

        if not np.all(np.isfinite(dyn_x)):
            raise ValueError(f"Non-finite features generated in dynamic_{split_name}")
        if dyn_x.shape[1:] != (TRAJECTORY_WINDOW_SIZE, TRAJECTORY_FEATURE_DIM):
            raise ValueError(f"Unexpected tensor shape {dyn_x.shape} in dynamic_{split_name}")

        out_path = out_dir / f"dynamic_{split_name}.npz"
        np.savez_compressed(
            out_path,
            features=dyn_x,
            labels=dyn_y,
            classes=classes_arr,
            sample_tags=dyn_tags,
        )

        j_total = int(np.sum(dyn_y == 0))
        z_total = int(np.sum(dyn_y == 1))
        nd_total = int(np.sum(dyn_y == 2))
        summary[split_name] = (len(dyn_x), j_total, z_total)
        print(
            f"  {split_name:5s}: {len(dyn_x):5d} clips "
            f"(J={j_total}, Z={z_total}, Non-Dynamic={nd_total}) -> {out_path}"
        )

    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for dynamic J/Z trajectory dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare leak-free dynamic J/Z and hard-negative trajectory datasets."
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=Path("data/features"),
        help="Directory containing Phase 2 alphabet_{train,val,test}.npz archives",
    )
    parser.add_argument(
        "--recorded-dir",
        type=Path,
        default=Path("data/raw/dynamic_letters"),
        help="Optional directory containing recorded webcam .npz clips",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for dynamic_{train,val,test}.npz (defaults to --features-dir)",
    )
    parser.add_argument(
        "--j-per-source",
        type=int,
        default=3,
        help="Synthetic J clips generated per source 'I' handshape",
    )
    parser.add_argument(
        "--z-per-source",
        type=int,
        default=3,
        help="Synthetic Z clips generated per source 'D' handshape",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=1.4,
        help="Ratio of Non-Dynamic clips relative to average J/Z class count",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    prepare_dynamic_datasets(
        features_dir=args.features_dir,
        recorded_dir=args.recorded_dir,
        output_dir=args.output_dir,
        j_per_source=args.j_per_source,
        z_per_source=args.z_per_source,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )
