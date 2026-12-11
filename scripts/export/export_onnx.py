#!/usr/bin/env python3
"""
scripts/export_onnx.py
ONNX Opset 17 export with numerical parity verification and class metadata generation.

Exports trained AlphabetMLP PyTorch weights to frontend/public/models/alphabet_mlp.onnx
with dynamic batch axis and Opset 17, validates structural integrity with onnx.checker,
verifies CPU numerical parity (< 1e-5 difference) against PyTorch reference outputs,
and generates frontend/public/models/alphabet_classes.json.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from asl.models.alphabet_mlp import INPUT_DIM, AlphabetMLP
from scripts.data.extract_landmarks import TARGET_CLASSES


def generate_test_vectors(num_vectors: int = 50, seed: int = 42) -> np.ndarray:
    """Generate realistic normalized landmark test vectors with single-hand presence."""
    rng = np.random.RandomState(seed)
    vectors = np.zeros((num_vectors, INPUT_DIM), dtype=np.float32)
    for i in range(num_vectors):
        if i % 3 == 0:
            # Slot 1 (Right hand)
            vectors[i, 64:127] = rng.uniform(-0.5, 0.5, 63)
            vectors[i, 127] = 1.0
        elif i % 3 == 1:
            # Slot 0 (Left hand)
            vectors[i, 0:63] = rng.uniform(-0.5, 0.5, 63)
            vectors[i, 63] = 1.0
        else:
            # Idle / zero presence (empty hands)
            pass
    return vectors


def export_and_verify(
    checkpoint_path: Path,
    onnx_output_path: Path,
    classes_json_path: Path,
    metrics_path: Optional[Path] = None,
    classes: Optional[List[str]] = None,
    tolerance: float = 1e-5,
    num_test_vectors: int = 50,
) -> float:
    """
    Exports PyTorch AlphabetMLP checkpoint to ONNX Opset 17 with dynamic batch axis,
    checks model integrity, verifies strict numerical parity, and writes classes json.
    """
    if classes is None:
        if metrics_path and metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                saved_metrics = json.load(f)
                if "classes" in saved_metrics:
                    classes = saved_metrics["classes"]
        if classes is None:
            classes = TARGET_CLASSES

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found at {checkpoint_path}")

    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    classes_json_path.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(classes)
    model = AlphabetMLP(input_dim=INPUT_DIM, num_classes=num_classes)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.randn(1, INPUT_DIM, dtype=torch.float32)

    print(f"Exporting PyTorch model to ONNX Opset 17: {onnx_output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        dynamo=False,
    )

    # Validate ONNX structural integrity
    print("Validating ONNX graph with onnx.checker...")
    onnx_model = onnx.load(str(onnx_output_path))
    onnx.checker.check_model(onnx_model)
    print("ONNX model graph structure is valid.")

    # Numerical Parity Check on CPU: PyTorch vs ONNX Runtime
    print(f"Verifying numerical parity across {num_test_vectors} CPU test vectors (tol < {tolerance})...")
    ort_session = ort.InferenceSession(str(onnx_output_path), providers=["CPUExecutionProvider"])

    test_vectors = generate_test_vectors(num_test_vectors)

    with torch.no_grad():
        torch_out = model(torch.from_numpy(test_vectors)).numpy()

    ort_out = ort_session.run(None, {"input": test_vectors})[0]

    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"Max absolute discrepancy (|y_pytorch - y_onnx|): {max_diff:.2e}")
    if max_diff >= tolerance:
        raise RuntimeError(f"PARITY FAILURE: max diff {max_diff} exceeds tolerance {tolerance}")
    print(f"[PASSED] Numerical parity check confirmed ({max_diff:.2e} < {tolerance}).")

    # Serialize canonical class mapping
    print(f"Writing synchronized {len(classes)}-class metadata to {classes_json_path}...")
    with open(classes_json_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    return max_diff


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export PyTorch AlphabetMLP to ONNX Opset 17.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/models/alphabet_mlp.pth"),
        help="Path to trained PyTorch .pth checkpoint",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=Path("data/models/alphabet_mlp_metrics.json"),
        help="Path to training metrics JSON containing canonical classes metadata",
    )
    parser.add_argument(
        "--onnx-output",
        type=Path,
        default=Path("frontend/public/models/alphabet_mlp.onnx"),
        help="Output path for exported ONNX model",
    )
    parser.add_argument(
        "--classes-output",
        type=Path,
        default=Path("frontend/public/models/alphabet_classes.json"),
        help="Output path for class names JSON metadata",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Maximum allowable float difference between PyTorch and ONNX Runtime",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_and_verify(
        checkpoint_path=args.checkpoint,
        metrics_path=args.metrics_path,
        onnx_output_path=args.onnx_output,
        classes_json_path=args.classes_output,
        tolerance=args.tolerance,
    )
