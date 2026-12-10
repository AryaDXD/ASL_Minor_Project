#!/usr/bin/env python3
"""
scripts/prepare_wlasl_data.py
Leak-free WLASL100 dataset preparation and --bootstrap-synthetic smoke-test generator.

Partitions clips by signer_id via GroupShuffleSplit strictly BEFORE applying
mirror_sequence augmentation, resamples variable-length clips to T=32 via
resample_clip_to_fixed_length, builds (32, 140) trajectory tensors, and persists
compressed .npz splits (allow_pickle=False).
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from asl.features.clip_resampler import WLASL_SEQUENCE_LENGTH, resample_clip_to_fixed_length
from asl.features.normalization import FEATURE_VECTOR_SIZE, FLOATS_PER_COORDINATE, POINTS_PER_HAND
from asl.features.trajectory import (
    ANCHORS_DIM,
    TRAJECTORY_FEATURE_DIM,
    build_trajectory_tensor,
    mirror_sequence,
)
from asl.models.wlasl_classifier import WLASL_NUM_CLASSES

WLASL100_DEFAULT_GLOSSES: Tuple[str, ...] = (
    "book", "drink", "computer", "before", "chair", "go", "who", "candy", "cousin", "deaf",
    "fine", "help", "no", "thin", "walk", "year", "yes", "all", "black", "cool",
    "finish", "hot", "like", "many", "mother", "now", "orange", "table", "thanksgiving", "what",
    "woman", "bed", "blue", "bowling", "can", "dog", "family", "fish", "graduate", "hat",
    "hearing", "kiss", "language", "later", "man", "shirt", "study", "tall", "white", "wrong",
    "accident", "apple", "bird", "change", "color", "corn", "cow", "dance", "dark", "doctor",
    "eat", "enjoy", "forget", "give", "last", "meet", "name", "nice", "play", "school",
    "short", "sister", "son", "stay", "sweet", "teacher", "tell", "thirsty", "time", "today",
    "tomorrow", "understand", "water", "week", "where", "why", "wife", "work", "write", "yesterday",
    "brother", "cat", "clean", "cold", "cry", "father", "friend", "happy", "home", "read",
)

assert len(WLASL100_DEFAULT_GLOSSES) == WLASL_NUM_CLASSES
assert len(set(WLASL100_DEFAULT_GLOSSES)) == WLASL_NUM_CLASSES


def _synthesize_gloss_clip(
    class_idx: int,
    signer_idx: int,
    num_frames: int,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic synthetic variable-length (N, 128) + (N, 8) clip for a gloss."""
    frames = np.zeros((num_frames, FEATURE_VECTOR_SIZE), dtype=np.float32)
    anchors = np.zeros((num_frames, ANCHORS_DIM), dtype=np.float32)

    # Deterministic class-specific handshape & trajectory signature
    angle_base = (class_idx / float(WLASL_NUM_CLASSES)) * 2.0 * np.pi
    freq = 1.0 + (class_idx % 5) * 0.35
    two_handed = (class_idx % 4) == 0

    t_norm = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    signer_scale = np.float32(0.10 + 0.015 * (signer_idx % 5))

    # Base handshape in Slot 1 (Right hand)
    pts_r = np.zeros((POINTS_PER_HAND, FLOATS_PER_COORDINATE), dtype=np.float32)
    for j in range(1, POINTS_PER_HAND):
        phase = angle_base + 0.3 * j
        pts_r[j, 0] = np.float32(0.35 * np.cos(phase))
        pts_r[j, 1] = np.float32(-0.15 * j / POINTS_PER_HAND - 0.1 * np.sin(phase))
        pts_r[j, 2] = np.float32(0.08 * np.sin(phase * 1.5))
    pts_r[9] = np.array([0.0, -1.0, 0.0], dtype=np.float32)

    for t in range(num_frames):
        theta = float(2.0 * np.pi * freq * t_norm[t] + angle_base)
        jitter = rng.normal(0.0, 0.008, size=(POINTS_PER_HAND, 3)).astype(np.float32)
        cur_r = pts_r + jitter
        cur_r[0] = 0.0
        frames[t, 64:127] = cur_r.reshape(-1)
        frames[t, 127] = np.float32(1.0)

        anchors[t, 4] = np.float32(0.55 + 0.12 * np.cos(theta))
        anchors[t, 5] = np.float32(0.45 + 0.12 * np.sin(theta))
        anchors[t, 6] = np.float32(0.02 * np.sin(2.0 * theta))
        anchors[t, 7] = signer_scale

        if two_handed:
            cur_l = cur_r.copy()
            cur_l[:, 0] = -cur_l[:, 0]
            frames[t, 0:63] = cur_l.reshape(-1)
            frames[t, 63] = np.float32(1.0)
            anchors[t, 0] = np.float32(0.45 - 0.12 * np.cos(theta))
            anchors[t, 1] = anchors[t, 5]
            anchors[t, 2] = anchors[t, 6]
            anchors[t, 3] = signer_scale

    return frames, anchors


def _synthesize_ood_clip(num_frames: int, rng: np.random.RandomState) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a non-WLASL resting or unstructured random-motion OOD clip."""
    frames = np.zeros((num_frames, FEATURE_VECTOR_SIZE), dtype=np.float32)
    anchors = np.zeros((num_frames, ANCHORS_DIM), dtype=np.float32)
    if rng.rand() < 0.35:
        # Resting / absent-hand frames
        return frames, anchors

    pts = rng.uniform(-0.6, 0.6, size=(POINTS_PER_HAND, 3)).astype(np.float32)
    pts[0] = 0.0
    for t in range(num_frames):
        cur = pts + rng.normal(0.0, 0.05, size=(POINTS_PER_HAND, 3)).astype(np.float32)
        cur[0] = 0.0
        frames[t, 64:127] = cur.reshape(-1)
        frames[t, 127] = np.float32(1.0)
        anchors[t, 4:7] = rng.uniform(0.1, 0.9, size=3).astype(np.float32)
        anchors[t, 7] = np.float32(0.12)
    return frames, anchors


def _split_records_by_signer(
    records: Sequence[Dict[str, Any]],
    seed: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Partition clip records strictly by signer_id via GroupShuffleSplit BEFORE any mirroring
    or augmentation to prevent train/test twin leakage (D-01, T-04-03).
    """
    if not records:
        return {"train": [], "val": [], "test": []}

    groups = np.array([str(r["signer_id"]) for r in records])
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct signer_id groups for train/val/test split, got {len(unique_groups)}"
        )

    indices = np.arange(len(records))
    holdout_ratio = val_size + test_size
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(gss_outer.split(indices, groups=groups))

    holdout_groups = groups[holdout_idx]
    if len(np.unique(holdout_groups)) < 2:
        raise ValueError("Holdout split must contain at least 2 distinct signers for val and test")

    rel_test = test_size / holdout_ratio
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
    val_rel, test_rel = next(gss_inner.split(holdout_idx, groups=holdout_groups))

    val_idx = holdout_idx[val_rel]
    test_idx = holdout_idx[test_rel]

    return {
        "train": [records[i] for i in train_idx],
        "val": [records[i] for i in val_idx],
        "test": [records[i] for i in test_idx],
    }


def _records_to_split_arrays(
    records: Sequence[Dict[str, Any]],
    gloss_to_idx: Dict[str, int],
    apply_mirror: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample each clip to T=32, build (32, 140) trajectory, and optionally mirror."""
    xs: List[np.ndarray] = []
    ys: List[int] = []
    signers: List[str] = []

    for rec in records:
        f32, a32 = resample_clip_to_fixed_length(rec["frames_128"], rec["anchors_8"])
        traj = build_trajectory_tensor(f32, a32)
        label = gloss_to_idx[rec["gloss"]]
        signer = str(rec["signer_id"])

        xs.append(traj)
        ys.append(label)
        signers.append(signer)

        if apply_mirror:
            xs.append(mirror_sequence(traj))
            ys.append(label)
            signers.append(signer)

    if not xs:
        return (
            np.zeros((0, WLASL_SEQUENCE_LENGTH, TRAJECTORY_FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype="<U32"),
        )

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(signers),
    )


def generate_synthetic_wlasl_dataset(
    output_dir: Path,
    num_signers: int = 10,
    clips_per_class_per_signer: int = 1,
    ood_clips: int = 40,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Generate deterministic synthetic WLASL100 train/val/test/ood_val archives
    with strict signer-independent GroupShuffleSplit prior to mirroring.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    glosses = list(WLASL100_DEFAULT_GLOSSES)
    gloss_to_idx = {g: i for i, g in enumerate(glosses)}

    records: List[Dict[str, Any]] = []
    for signer_idx in range(num_signers):
        signer_id = f"syn_signer_{signer_idx:02d}"
        for class_idx, gloss in enumerate(glosses):
            for _ in range(clips_per_class_per_signer):
                num_frames = int(rng.randint(12, 61))
                frames_128, anchors_8 = _synthesize_gloss_clip(
                    class_idx, signer_idx, num_frames, rng
                )
                records.append(
                    {
                        "frames_128": frames_128,
                        "anchors_8": anchors_8,
                        "gloss": gloss,
                        "signer_id": signer_id,
                    }
                )

    splits = _split_records_by_signer(records, seed=seed)
    classes_arr = np.asarray(glosses)
    counts: Dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        apply_mirror = split_name == "train"
        x, y, s = _records_to_split_arrays(splits[split_name], gloss_to_idx, apply_mirror=apply_mirror)
        np.savez_compressed(
            output_dir / f"{split_name}.npz",
            features=x,
            labels=y,
            classes=classes_arr,
            signer_ids=s,
        )
        counts[split_name] = int(x.shape[0])

    # Held-out OOD non-WLASL / resting clips for threshold calibration
    ood_xs: List[np.ndarray] = []
    for _ in range(ood_clips):
        n_f = int(rng.randint(12, 48))
        of, oa = _synthesize_ood_clip(n_f, rng)
        f32, a32 = resample_clip_to_fixed_length(of, oa)
        ood_xs.append(build_trajectory_tensor(f32, a32))
    ood_arr = np.stack(ood_xs, axis=0).astype(np.float32)
    np.savez_compressed(output_dir / "ood_val.npz", features=ood_arr)
    counts["ood_val"] = int(ood_arr.shape[0])

    return counts


def prepare_wlasl_dataset(
    raw_dir: Path,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Prepare real extracted WLASL100 .npz clips into leak-free train/val/test archives.
    Partitions clips by signer_id via GroupShuffleSplit strictly BEFORE mirroring.
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(raw_dir.rglob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No extracted .npz clips found in {raw_dir}")

    records: List[Dict[str, Any]] = []
    gloss_set = set()
    for path in npz_files:
        with np.load(path, allow_pickle=False) as d:
            gloss = str(d["gloss"]).strip().lower()
            signer_id = str(d["signer_id"]).strip()
            frames_128 = np.asarray(d["frames_128"], dtype=np.float32)
            anchors_8 = np.asarray(d["anchors_8"], dtype=np.float32)
        gloss_set.add(gloss)
        records.append(
            {
                "frames_128": frames_128,
                "anchors_8": anchors_8,
                "gloss": gloss,
                "signer_id": signer_id,
            }
        )

    glosses = sorted(gloss_set)
    gloss_to_idx = {g: i for i, g in enumerate(glosses)}
    splits = _split_records_by_signer(records, seed=seed)
    classes_arr = np.asarray(glosses)
    counts: Dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        apply_mirror = split_name == "train"
        x, y, s = _records_to_split_arrays(splits[split_name], gloss_to_idx, apply_mirror=apply_mirror)
        np.savez_compressed(
            output_dir / f"{split_name}.npz",
            features=x,
            labels=y,
            classes=classes_arr,
            signer_ids=s,
        )
        counts[split_name] = int(x.shape[0])

    return counts


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free WLASL100 trajectory datasets.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/wlasl100"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/features/wlasl100"))
    parser.add_argument("--bootstrap-synthetic", action="store_true")
    parser.add_argument("--num-signers", type=int, default=10)
    parser.add_argument("--clips-per-class", type=int, default=1)
    parser.add_argument("--ood-clips", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.bootstrap_synthetic:
        counts = generate_synthetic_wlasl_dataset(
            output_dir=args.output_dir,
            num_signers=args.num_signers,
            clips_per_class_per_signer=args.clips_per_class,
            ood_clips=args.ood_clips,
            seed=args.seed,
        )
    else:
        counts = prepare_wlasl_dataset(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            seed=args.seed,
        )

    print(f"Prepared WLASL100 dataset at {args.output_dir}: {counts}")


if __name__ == "__main__":
    main()
