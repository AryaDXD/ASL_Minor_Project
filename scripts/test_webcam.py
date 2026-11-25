#!/usr/bin/env python3
"""
scripts/test_webcam.py
Quick standalone OpenCV webcam tester for live ASL Alphabet recognition.
Runs MediaPipe hand landmark extraction + ONNX Runtime AlphabetMLP locally.
"""

import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from asl.features.normalization import normalize_frame

MODEL_PATH = Path("frontend/public/models/alphabet_mlp.onnx")
CLASSES_PATH = Path("frontend/public/models/alphabet_classes.json")
LANDMARKER_PATH = Path("frontend/public/models/hand_landmarker.task")
DEFAULT_THRESHOLD = 0.70


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def main():
    if not MODEL_PATH.exists() or not CLASSES_PATH.exists() or not LANDMARKER_PATH.exists():
        print("Error: Required model, landmarker, or classes JSON not found. Run scripts/export_onnx.py first.")
        return

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)

    print(f"Loading ONNX model from {MODEL_PATH}...")
    ort_session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])

    print(f"Loading MediaPipe HandLandmarker from {LANDMARKER_PATH}...")
    base_options = python.BaseOptions(model_asset_path=str(LANDMARKER_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("\n--- Starting Live ASL Alphabet Recognition ---")
    print("Press 'q' in the video window to quit.\n")

    frame_timestamp_ms = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Selfie mirror
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            frame_timestamp_ms += 33
            detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

            hands_payload = []
            if detection_result.hand_landmarks:
                for i, landmarks in enumerate(detection_result.hand_landmarks):
                    handedness = "Right"
                    score = 1.0
                    if detection_result.handedness and i < len(detection_result.handedness):
                        cat = detection_result.handedness[i]
                        if cat:
                            handedness = cat[0].category_name
                            score = cat[0].score

                    hands_payload.append({
                        "landmarks": landmarks,
                        "handedness": handedness,
                        "score": score,
                    })

                    # Draw landmark dots
                    for lm in landmarks:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            tensor = normalize_frame(hands_payload)
            is_zero_presence = (tensor[63] == 0.0 and tensor[127] == 0.0)

            status_text = "IDLE (No Hand)"
            color = (128, 128, 128)
            runner_up_text = ""

            if not is_zero_presence:
                t0 = time.perf_counter()
                input_tensor = tensor.reshape(1, 128)
                logits = ort_session.run(None, {"input": input_tensor})[0][0]
                probs = softmax(logits)
                if len(classes) != len(probs):
                    raise ValueError(f"Class count mismatch: {len(classes)} labels vs {len(probs)} logits")
                latency_ms = (time.perf_counter() - t0) * 1000

                top_indices = np.argsort(probs)[::-1]
                top1_idx = top_indices[0]
                top1_label = classes[top1_idx]
                top1_conf = probs[top1_idx]

                runner_ups = [(classes[i], probs[i]) for i in top_indices[1:4]]
                runner_up_text = " | ".join([f"{lbl}: {p*100:.0f}%" for lbl, p in runner_ups])

                if top1_label == "nothing" or top1_conf < DEFAULT_THRESHOLD:
                    status_text = f"UNCERTAIN ({top1_label}: {top1_conf*100:.0f}%) [{latency_ms:.1f}ms]"
                    color = (0, 165, 255)  # Orange/Amber
                else:
                    status_text = f"LETTER: {top1_label} ({top1_conf*100:.1f}%) [{latency_ms:.1f}ms]"
                    color = (0, 255, 0) if top1_conf >= 0.85 else (255, 255, 0)  # Green or Cyan

            # Overlay HUD Box
            cv2.rectangle(frame, (10, 10), (w - 10, 85), (20, 20, 20), -1)
            cv2.rectangle(frame, (10, 10), (w - 10, 85), color, 2)
            cv2.putText(frame, status_text, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            if runner_up_text:
                cv2.putText(frame, f"Runner-ups: {runner_up_text}", (25, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("ASL Alphabet Live Recognition (Press 'q' to exit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
