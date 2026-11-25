#!/usr/bin/env python3
"""
scripts/extract_landmarks.py
Offline landmark feature extraction with MediaPipe Tasks Vision and symmetric hand mirroring.

Extracts 128-float normalized landmark representations from Kaggle ASL Alphabet dataset
for 24 static letters + 'nothing' (25 classes total) and applies symmetric hand invariance
augmentation (D-03) to eliminate handedness bias.
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Configure matplotlib temporary dir before importing mediapipe (WR-03)
os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split

from asl.features.normalization import (
    FEATURE_VECTOR_SIZE,
    FLOATS_PER_COORDINATE,
    FLOATS_PER_HAND,
    POINTS_PER_HAND,
    normalize_frame,
)

# 24 static letters (excluding motion letters J and Z per D-01) + 'nothing'
TARGET_CLASSES: List[str] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y",
    "nothing",
]

# Worker global detector handle for multiprocessing
_worker_detector: Optional[vision.HandLandmarker] = None


def init_worker(model_path: str) -> None:
    """Initialize a MediaPipe HandLandmarker in each worker process."""
    global _worker_detector
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
    _worker_detector = vision.HandLandmarker.create_from_options(options)


def mirror_normalized_tensor(tensor: np.ndarray) -> np.ndarray:
    """
    Inverts x coordinates (x -> -x) and cleanly swaps Left Hand (Slot 0, indices 0..63)
    and Right Hand (Slot 1, indices 64..127) per Decision D-03 to eliminate handedness bias.

    - If Slot 1 is present, inverts x coords (x -> -x), writes them to Slot 0 (0..62),
      sets flag at 63 to 1.0, and zeros Slot 1.
    - If Slot 0 is present, inverts x coords (x -> -x), writes them to Slot 1 (64..126),
      sets flag at 127 to 1.0, and zeros Slot 0.
    """
    mirrored = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    slot0_present = bool(tensor[63] == 1.0)
    slot1_present = bool(tensor[127] == 1.0)

    # Slot 0 (Left Hand) mirrored into Slot 1 (Right Hand)
    if slot0_present:
        for i in range(POINTS_PER_HAND):
            src_base = i * FLOATS_PER_COORDINATE
            dst_base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            mirrored[dst_base] = -tensor[src_base]          # Invert x
            mirrored[dst_base + 1] = tensor[src_base + 1]  # Preserve y
            mirrored[dst_base + 2] = tensor[src_base + 2]  # Preserve z
        mirrored[127] = np.float32(1.0)

    # Slot 1 (Right Hand) mirrored into Slot 0 (Left Hand)
    if slot1_present:
        for i in range(POINTS_PER_HAND):
            src_base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            dst_base = i * FLOATS_PER_COORDINATE
            mirrored[dst_base] = -tensor[src_base]          # Invert x
            mirrored[dst_base + 1] = tensor[src_base + 1]  # Preserve y
            mirrored[dst_base + 2] = tensor[src_base + 2]  # Preserve z
        mirrored[63] = np.float32(1.0)

    return mirrored


def extract_features_from_image(image_path: str, is_idle_class: bool = False) -> Optional[np.ndarray]:
    """
    Runs hand landmark detection and deterministic normalization on a single image.
    Returns 128-float normalized tensor or None if detection failed on an active sign.
    """
    global _worker_detector
    if _worker_detector is None:
        raise RuntimeError("Worker detector not initialized")

    try:
        mp_image = mp.Image.create_from_file(image_path)
        detection_result = _worker_detector.detect(mp_image)
    except Exception:
        return None

    if not detection_result.hand_landmarks:
        if is_idle_class:
            # Idle / Background class naturally has no hands visible
            return np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
        # Discard images where hand detection failed on active alphabet letters (T-02-01)
        return None

    hands: List[Dict[str, Any]] = []
    for i in range(len(detection_result.hand_landmarks)):
        handedness = "Right"
        score = 1.0
        if detection_result.handedness and i < len(detection_result.handedness):
            categories = detection_result.handedness[i]
            if categories:
                handedness = categories[0].category_name
                score = categories[0].score

        hands.append({
            "landmarks": detection_result.hand_landmarks[i],
            "handedness": handedness,
            "score": score,
        })

    tensor = normalize_frame(hands)
    # Check that at least one hand presence flag is set (unless idle)
    if not is_idle_class and tensor[63] == 0.0 and tensor[127] == 0.0:
        return None

    return tensor


def _process_task(args: Tuple[str, bool]) -> Optional[np.ndarray]:
    """Helper for multiprocessing map."""
    path, is_idle = args
    return extract_features_from_image(path, is_idle)


def extract_dataset(
    dataset_dir: Path,
    model_path: Path,
    output_dir: Path,
    samples_per_class: int = 600,
    max_workers: int = 8,
    seed: int = 42,
) -> Tuple[int, int, int]:
    """
    Extracts landmarks across 25 classes with symmetric hand augmentation and saves
    stratified train/val/test splits to compressed NumPy archives.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    all_features: List[np.ndarray] = []
    all_labels: List[int] = []

    print(f"Starting landmark extraction from {dataset_dir}...")
    print(f"Target classes ({len(TARGET_CLASSES)}): {TARGET_CLASSES}")
    print(f"Targeting ~{samples_per_class} valid source images per class (doubled with D-03 mirroring)...")

    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker, initargs=(str(model_path),)) as executor:
        for class_idx, class_name in enumerate(TARGET_CLASSES):
            class_folder = dataset_dir / class_name
            if not class_folder.exists():
                raise FileNotFoundError(f"Dataset folder for class '{class_name}' not found at {class_folder}")

            image_paths = sorted(glob.glob(str(class_folder / "*.*")))
            # Filter image files
            image_paths = [
                p for p in image_paths
                if p.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            rng.shuffle(image_paths)

            # We process images in chunks until we acquire samples_per_class valid detections
            valid_class_tensors: List[np.ndarray] = []
            chunk_size = max(50, samples_per_class)
            is_idle = (class_name == "nothing")

            for offset in range(0, len(image_paths), chunk_size):
                if len(valid_class_tensors) >= samples_per_class:
                    break

                batch_paths = image_paths[offset : offset + chunk_size]
                task_args = [(p, is_idle) for p in batch_paths]
                results = list(executor.map(_process_task, task_args))

                for tensor in results:
                    if tensor is not None:
                        valid_class_tensors.append(tensor)
                        if len(valid_class_tensors) >= samples_per_class:
                            break

            print(f"  Class [{class_idx:02d}] '{class_name}': extracted {len(valid_class_tensors)} valid samples.")

            # Append unique source tensors only (CR-01: partition BEFORE augmentation)
            for tensor in valid_class_tensors:
                all_features.append(tensor)
                all_labels.append(class_idx)

    features_arr = np.array(all_features, dtype=np.float32)
    labels_arr = np.array(all_labels, dtype=np.int64)
    classes_arr = np.array(TARGET_CLASSES)

    print(f"\nTotal unique extracted source samples: {len(features_arr)}")
    print(f"Source feature matrix shape: {features_arr.shape}, Labels shape: {labels_arr.shape}")

    # CR-01: Stratified Train (70%), Validation (15%), Test (15%) splits on SOURCE images BEFORE augmentation
    train_src, temp_src, train_lbl, temp_lbl = train_test_split(
        features_arr,
        labels_arr,
        test_size=0.30,
        random_state=seed,
        stratify=labels_arr,
    )

    val_src, test_src, val_lbl, test_lbl = train_test_split(
        temp_src,
        temp_lbl,
        test_size=0.50,
        random_state=seed,
        stratify=temp_lbl,
    )

    # Apply D-03 symmetric mirroring independently within each partition
    def augment_partition(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        aug_x, aug_y = [], []
        for tensor, label in zip(x, y):
            aug_x.append(tensor)
            aug_y.append(label)
            aug_x.append(mirror_normalized_tensor(tensor))
            aug_y.append(label)
        return np.array(aug_x, dtype=np.float32), np.array(aug_y, dtype=np.int64)

    train_x, train_y = augment_partition(train_src, train_lbl)
    val_x, val_y = augment_partition(val_src, val_lbl)
    test_x, test_y = augment_partition(test_src, test_lbl)

    # Save to data/features/
    train_path = output_dir / "alphabet_train.npz"
    val_path = output_dir / "alphabet_val.npz"
    test_path = output_dir / "alphabet_test.npz"

    np.savez_compressed(train_path, features=train_x, labels=train_y, classes=classes_arr)
    np.savez_compressed(val_path, features=val_x, labels=val_y, classes=classes_arr)
    np.savez_compressed(test_path, features=test_x, labels=test_y, classes=classes_arr)

    print(f"Saved leak-free stratified splits to {output_dir} (with D-03 mirroring per partition):")
    print(f"  Train:      {len(train_x)} samples ({len(train_src)} source) -> {train_path}")
    print(f"  Validation: {len(val_x)} samples ({len(val_src)} source) -> {val_path}")
    print(f"  Test:       {len(test_x)} samples ({len(test_src)} source) -> {test_path}")

    return len(train_x), len(val_x), len(test_x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 128-float landmarks from Kaggle ASL Alphabet dataset.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset/ASL_Alphabet_Dataset/asl_alphabet_train"),
        help="Path to Kaggle ASL Alphabet training directory",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("frontend/public/models/hand_landmarker.task"),
        help="Path to MediaPipe Tasks hand_landmarker.task model bundle",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/features"),
        help="Output directory for serialized .npz feature partitions",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=600,
        help="Number of source image samples per class before doubling with D-03 mirroring",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of parallel worker processes for MediaPipe extraction",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling and train/val/test partitioning",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_dataset(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        output_dir=args.output_dir,
        samples_per_class=args.samples_per_class,
        max_workers=args.num_workers,
        seed=args.seed,
    )
