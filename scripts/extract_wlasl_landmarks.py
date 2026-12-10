#!/usr/bin/env python3
"""
scripts/extract_wlasl_landmarks.py
Offline WLASL100 MP4 landmark extractor using MediaPipe Tasks Vision HandLandmarker.

Ingests dataset/WLASL100/WLASL_v0.3.json and dataset/WLASL100/videos/*.mp4,
extracts 128-float normalized hand landmarks + 8-float wrist anchors per frame,
and saves compressed .npz archives (allow_pickle=False) without storing raw frames.
"""

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Configure matplotlib temporary dir before importing mediapipe (WR-03)
os.environ.setdefault("MPLCONFIGDIR", "/tmp")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from asl.features.normalization import FEATURE_VECTOR_SIZE, normalize_frame
from asl.features.trajectory import ANCHORS_DIM, extract_hand_anchors

logger = logging.getLogger(__name__)

_worker_detector: Optional[vision.HandLandmarker] = None


def init_worker(model_path: str) -> None:
    """Initialize a MediaPipe HandLandmarker in each worker process."""
    global _worker_detector
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
    _worker_detector = vision.HandLandmarker.create_from_options(options)


def _extract_hands_from_result(detection_result: Any) -> List[Dict[str, Any]]:
    hands: List[Dict[str, Any]] = []
    if not detection_result.hand_landmarks:
        return hands

    for i in range(len(detection_result.hand_landmarks)):
        handedness = "Right"
        score = 1.0
        if detection_result.handedness and i < len(detection_result.handedness):
            categories = detection_result.handedness[i]
            if categories:
                handedness = categories[0].category_name
                score = categories[0].score

        hands.append(
            {
                "landmarks": detection_result.hand_landmarks[i],
                "handedness": handedness,
                "score": score,
            }
        )
    return hands


def _compute_frame_bounds(
    frame_start: int,
    frame_end: int,
    annotated_fps: float,
    actual_fps: float,
) -> Tuple[int, int]:
    """Convert 1-indexed WLASL frame bounds to 0-indexed bounds, rescaling if FPS differs."""
    start_0 = max(0, int(frame_start) - 1)
    end_0 = -1 if int(frame_end) == -1 else max(start_0, int(frame_end) - 1)

    if annotated_fps > 0.0 and actual_fps > 0.0 and abs(annotated_fps - actual_fps) > 1e-3:
        scale = actual_fps / annotated_fps
        start_0 = max(0, int(round(start_0 * scale)))
        if end_0 != -1:
            end_0 = max(start_0, int(round(end_0 * scale)))

    return start_0, end_0


def extract_video_clip_landmarks(
    video_path: Path,
    frame_start: int = 1,
    frame_end: int = -1,
    annotated_fps: float = 25.0,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Extract (N, 128) normalized landmarks and (N, 8) hand anchors from a video clip.
    Returns None if the video is missing, corrupt, or yields zero frames.
    """
    global _worker_detector
    if _worker_detector is None:
        raise RuntimeError("Worker detector not initialized")

    if not video_path.exists():
        logger.warning("Missing video file: %s", video_path)
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Failed to open video file: %s", video_path)
        cap.release()
        return None

    try:
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        start_idx, end_idx = _compute_frame_bounds(frame_start, frame_end, annotated_fps, actual_fps)

        frames_list: List[np.ndarray] = []
        anchors_list: List[np.ndarray] = []

        frame_idx = 0
        while True:
            ok, bgr_frame = cap.read()
            if not ok:
                break

            if frame_idx < start_idx:
                frame_idx += 1
                continue
            if end_idx != -1 and frame_idx > end_idx:
                break

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection = _worker_detector.detect(mp_image)

            hands = _extract_hands_from_result(detection)
            if hands:
                frames_list.append(normalize_frame(hands))
                anchors_list.append(extract_hand_anchors(hands))
            else:
                frames_list.append(np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32))
                anchors_list.append(np.zeros(ANCHORS_DIM, dtype=np.float32))

            frame_idx += 1

        if not frames_list:
            logger.warning("No frames decoded from video: %s", video_path)
            return None

        return (
            np.stack(frames_list, axis=0).astype(np.float32),
            np.stack(anchors_list, axis=0).astype(np.float32),
        )
    except Exception as exc:
        logger.warning("Error processing video %s: %s", video_path, exc)
        return None
    finally:
        cap.release()


def _process_instance_task(args: Tuple[str, str, str, str, int, int, float, str]) -> Optional[str]:
    """Worker task to extract and persist one WLASL instance .npz file."""
    video_path_str, out_path_str, gloss, signer_id, frame_start, frame_end, fps, split = args
    result = extract_video_clip_landmarks(
        video_path=Path(video_path_str),
        frame_start=frame_start,
        frame_end=frame_end,
        annotated_fps=fps,
    )
    if result is None:
        return None

    frames_128, anchors_8 = result
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        frames_128=frames_128,
        anchors_8=anchors_8,
        gloss=np.asarray(gloss),
        signer_id=np.asarray(signer_id),
        split=np.asarray(split),
        video_id=np.asarray(Path(video_path_str).stem),
    )
    return str(out_path)


def extract_wlasl_dataset(
    dataset_dir: Path,
    model_path: Path,
    output_dir: Path,
    max_glosses: int = 100,
    max_workers: int = 4,
) -> int:
    """
    Extract landmarks for WLASL100 instances listed in WLASL_v0.3.json.
    Returns the number of clips successfully extracted.
    """
    index_path = dataset_dir / "WLASL_v0.3.json"
    videos_dir = dataset_dir / "videos"
    if not index_path.exists():
        raise FileNotFoundError(f"WLASL index not found: {index_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"MediaPipe hand_landmarker.task not found: {model_path}")

    with open(index_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    tasks: List[Tuple[str, str, str, str, int, int, float, str]] = []

    for entry in entries[:max_glosses]:
        gloss = str(entry["gloss"]).strip().lower()
        for inst in entry.get("instances", []):
            video_id = str(inst["video_id"]).strip()
            video_path = videos_dir / f"{video_id}.mp4"
            if not video_path.exists():
                continue
            signer_id = str(inst.get("signer_id", f"unknown_{video_id}"))
            frame_start = int(inst.get("frame_start", 1))
            frame_end = int(inst.get("frame_end", -1))
            fps = float(inst.get("fps", 25.0))
            split = str(inst.get("split", "train"))
            out_path = output_dir / gloss / f"{video_id}.npz"
            tasks.append(
                (str(video_path), str(out_path), gloss, signer_id, frame_start, frame_end, fps, split)
            )

    if not tasks:
        logger.warning("No matching MP4 videos found under %s", videos_dir)
        return 0

    extracted = 0
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=init_worker,
        initargs=(str(model_path),),
    ) as executor:
        for res in executor.map(_process_instance_task, tasks):
            if res is not None:
                extracted += 1

    return extracted


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Extract WLASL100 video landmarks with MediaPipe.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset/WLASL100"))
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("frontend/public/models/hand_landmarker.task"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/wlasl100"))
    parser.add_argument("--max-glosses", type=int, default=100)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    count = extract_wlasl_dataset(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        output_dir=args.output_dir,
        max_glosses=args.max_glosses,
        max_workers=args.max_workers,
    )
    logger.info("Extracted %d WLASL100 clips into %s", count, args.output_dir)


if __name__ == "__main__":
    main()
