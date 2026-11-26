#!/usr/bin/env python3
"""
scripts/record_dynamic_letters.py
Guided webcam landmark clip recorder for dynamic ASL letters (J, Z) and static Non-Dynamic negatives.

Processes UNFLIPPED raw camera frames through MediaPipe HandLandmarker (matching browser
useHandLandmarker.ts coordinates) while mirroring ONLY the local cv2.imshow display preview.
Persists anonymized float32 landmark arrays only (.npz) with zero raw video/image writes (D-01, D-02, DEP-03).
"""

import argparse
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from asl.features.normalization import FEATURE_VECTOR_SIZE, normalize_frame
from asl.features.trajectory import ANCHORS_DIM, TRAJECTORY_WINDOW_SIZE, extract_hand_anchors

TARGET_DYNAMIC_LABELS: Tuple[str, ...] = ("J", "Z", "Non-Dynamic")

_LABEL_PROMPTS: Dict[str, str] = {
    "J": "Trace 'J': pinky extended, move down and curve hook",
    "Z": "Trace 'Z': index extended, zigzag right -> diag-left -> right",
    "Non-Dynamic": "Negative hold/motion: steady I, D, or non-J/Z transition",
}

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for guided dynamic landmark clip recording."""
    parser = argparse.ArgumentParser(
        description="Guided webcam landmark clip recorder for dynamic ASL letters J and Z."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/dynamic_letters"),
        help="Directory for saved anonymized .npz landmark clips (default: data/raw/dynamic_letters)",
    )
    parser.add_argument(
        "--signer-id",
        type=str,
        default="signer_01",
        help="Signer identifier recorded in clip metadata for signer-independent splits",
    )
    parser.add_argument(
        "--label",
        type=str,
        choices=[*TARGET_DYNAMIC_LABELS, "all"],
        default="all",
        help="Target capture label ('J', 'Z', 'Non-Dynamic', or 'all' interactive cycling)",
    )
    parser.add_argument(
        "--frames-per-clip",
        type=int,
        default=TRAJECTORY_WINDOW_SIZE,
        help=f"Number of consecutive frames per recorded clip (default: {TRAJECTORY_WINDOW_SIZE})",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV VideoCapture device index (default: 0)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("frontend/public/models/hand_landmarker.task"),
        help="Path to MediaPipe Tasks hand_landmarker.task model bundle",
    )
    args = parser.parse_args(argv)
    if args.frames_per_clip <= 0:
        parser.error("--frames-per-clip must be a positive integer")
    return args


def _validate_identifier(value: str, field_name: str) -> str:
    """Ensure metadata tokens used in filenames contain only safe identifier characters."""
    cleaned = str(value).strip()
    if not cleaned or not _SAFE_TOKEN_RE.match(cleaned):
        raise ValueError(
            f"{field_name} must be non-empty and match [A-Za-z0-9_-]+, got {value!r}"
        )
    return cleaned


def validate_clip_payload(frames_128: np.ndarray, anchors_8: np.ndarray, label: str) -> None:
    """
    Validate clip tensor shapes, target label, and strict finiteness before serialization.
    Mitigates T-03-01 by rejecting NaN/Inf or malformed dimensions.
    """
    if label not in TARGET_DYNAMIC_LABELS:
        raise ValueError(
            f"Invalid label {label!r}; expected one of {TARGET_DYNAMIC_LABELS}"
        )

    frames = np.asarray(frames_128, dtype=np.float32)
    anchors = np.asarray(anchors_8, dtype=np.float32)

    if frames.ndim != 2 or frames.shape[0] < 1 or frames.shape[1] != FEATURE_VECTOR_SIZE:
        raise ValueError(
            f"frames_128 must have shape (T>=1, {FEATURE_VECTOR_SIZE}), got {frames.shape}"
        )
    if anchors.ndim != 2 or anchors.shape != (frames.shape[0], ANCHORS_DIM):
        raise ValueError(
            f"anchors_8 must have shape ({frames.shape[0]}, {ANCHORS_DIM}), got {anchors.shape}"
        )
    if not np.all(np.isfinite(frames)) or not np.all(np.isfinite(anchors)):
        raise ValueError("Clip payload contains non-finite (NaN or Inf) landmark values")


def save_landmark_clip(
    output_dir: Path,
    frames_128: np.ndarray,
    anchors_8: np.ndarray,
    label: str,
    signer_id: str,
    take_id: str,
) -> Path:
    """
    Validate and serialize an anonymized landmark clip to compressed .npz format.
    Persists landmark feature arrays and string metadata ONLY — zero raw pixels or video.
    """
    validate_clip_payload(frames_128, anchors_8, label)
    safe_signer = _validate_identifier(signer_id, "signer_id")
    safe_take = _validate_identifier(take_id, "take_id")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = target_dir.resolve()

    filename = f"{label}_{safe_signer}_{safe_take}.npz"
    clip_path = (target_dir / filename).resolve()
    if clip_path.parent != resolved_dir:
        raise ValueError(f"Resolved clip path {clip_path} escapes output_dir {resolved_dir}")

    np.savez_compressed(
        clip_path,
        frames_128=np.asarray(frames_128, dtype=np.float32),
        anchors_8=np.asarray(anchors_8, dtype=np.float32),
        label=np.asarray(label),
        signer_id=np.asarray(safe_signer),
        take_id=np.asarray(safe_take),
    )
    return clip_path


def _detection_to_hands_payload(detection_result: Any) -> List[Dict[str, Any]]:
    """Convert MediaPipe HandLandmarkerResult into normalize_frame/extract_hand_anchors payload."""
    hands_payload: List[Dict[str, Any]] = []
    if not detection_result.hand_landmarks:
        return hands_payload

    for i, landmarks in enumerate(detection_result.hand_landmarks):
        handedness = "Right"
        score = 1.0
        if detection_result.handedness and i < len(detection_result.handedness):
            categories = detection_result.handedness[i]
            if categories:
                handedness = categories[0].category_name
                score = categories[0].score
        hands_payload.append(
            {
                "landmarks": landmarks,
                "handedness": handedness,
                "score": score,
            }
        )
    return hands_payload


def record_dynamic_clips(args: argparse.Namespace) -> None:
    """
    Run interactive webcam capture loop extracting landmarks from UNFLIPPED camera frames
    while horizontally mirroring only the local display preview.
    """
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: MediaPipe model bundle not found at {model_path}")
        return

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        detector.close()
        print(f"Error: Could not open webcam at camera index {args.camera_index}.")
        return

    current_label = "J" if args.label == "all" else args.label
    recording = False
    recorded_frames: List[np.ndarray] = []
    recorded_anchors: List[np.ndarray] = []
    saved_counts: Dict[str, int] = {lbl: 0 for lbl in TARGET_DYNAMIC_LABELS}
    frame_timestamp_ms = 0
    last_saved_msg = ""

    print("\n--- Dynamic ASL Landmark Clip Recorder (Landmark-Only, Zero Video Saved) ---")
    print("Controls: [Space] Start/Stop clip | [1] J | [2] Z | [3] Non-Dynamic | [Q] Quit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Critical browser alignment: evaluate UNFLIPPED RGB frames via MediaPipe
            # (matching frontend/src/hooks/useHandLandmarker.ts on raw <video>).
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            frame_timestamp_ms += 33
            detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

            hands_payload = _detection_to_hands_payload(detection_result)
            frame_128 = normalize_frame(hands_payload)
            anchor_8 = extract_hand_anchors(hands_payload)

            if recording:
                recorded_frames.append(frame_128)
                recorded_anchors.append(anchor_8)
                if len(recorded_frames) >= args.frames_per_clip:
                    take_idx = int(time.time() * 1000)
                    take_id = f"take_{take_idx}"
                    saved_path = save_landmark_clip(
                        output_dir=args.output_dir,
                        frames_128=np.stack(recorded_frames, axis=0),
                        anchors_8=np.stack(recorded_anchors, axis=0),
                        label=current_label,
                        signer_id=args.signer_id,
                        take_id=take_id,
                    )
                    saved_counts[current_label] += 1
                    last_saved_msg = f"Saved {saved_path.name}"
                    print(last_saved_msg)
                    recording = False
                    recorded_frames.clear()
                    recorded_anchors.clear()

            # Flip ONLY the display copy for intuitive selfie-mirror feedback
            display_frame = cv2.flip(frame, 1)
            h, w, _ = display_frame.shape

            for hand in hands_payload:
                for lm in hand["landmarks"]:
                    cx = int((1.0 - lm.x) * w)
                    cy = int(lm.y * h)
                    cv2.circle(display_frame, (cx, cy), 4, (0, 229, 255), -1)

            banner_color = (0, 120, 255) if recording else (34, 197, 94)
            state_label = (
                f"RECORDING [{current_label}] {len(recorded_frames)}/{args.frames_per_clip}"
                if recording
                else f"READY [{current_label}] - Press [Space] to record ({args.frames_per_clip} frames)"
            )
            cv2.rectangle(display_frame, (10, 10), (w - 10, 115), (15, 23, 42), -1)
            cv2.rectangle(display_frame, (10, 10), (w - 10, 115), banner_color, 2)
            cv2.putText(
                display_frame, state_label, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, banner_color, 2
            )
            cv2.putText(
                display_frame,
                _LABEL_PROMPTS[current_label],
                (24, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (226, 232, 240),
                1,
            )
            counts_summary = (
                f"Saved J:{saved_counts['J']} Z:{saved_counts['Z']} "
                f"Non-Dyn:{saved_counts['Non-Dynamic']} | [1]J [2]Z [3]Neg [Space]Rec [Q]Quit"
            )
            cv2.putText(
                display_frame,
                counts_summary,
                (24, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (148, 163, 184),
                1,
            )

            cv2.imshow("Dynamic ASL Landmark Recorder (Press 'q' to quit)", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                current_label = "J"
                recording = False
                recorded_frames.clear()
                recorded_anchors.clear()
            elif key == ord("2"):
                current_label = "Z"
                recording = False
                recorded_frames.clear()
                recorded_anchors.clear()
            elif key == ord("3"):
                current_label = "Non-Dynamic"
                recording = False
                recorded_frames.clear()
                recorded_anchors.clear()
            elif key == ord(" "):
                if recording:
                    recording = False
                    recorded_frames.clear()
                    recorded_anchors.clear()
                else:
                    recording = True
                    recorded_frames.clear()
                    recorded_anchors.clear()
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    record_dynamic_clips(parse_args())
