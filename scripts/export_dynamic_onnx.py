#!/usr/bin/env python3
"""
scripts/export_dynamic_onnx.py
ONNX Opset 17 export for DynamicJZGRU with CPU ORT numerical parity check and metadata export.

Loads data/models/dynamic_jz.pth strictly with weights_only=True (T-03-05), exports
frontend/public/models/dynamic_jz.onnx with dynamic batch axis and Opset 17 (dynamo=False),
validates with onnx.checker.check_model, verifies < 1e-5 CPU ORT parity across batch sizes
1, 8, and 32 (T-03-06), and writes frontend/public/models/dynamic_jz_classes.json.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from asl.models.dynamic_jz import (
    DYNAMIC_CLASSES,
    DYNAMIC_INPUT_DIM,
    DYNAMIC_SEQUENCE_LENGTH,
    DynamicJZGRU,
)


def generate_dynamic_test_sequences(batch_size: int, seed: int = 42) -> np.ndarray:
    """Generate deterministic, finite (batch_size, 24, 140) float32 trajectory sequences."""
    rng = np.random.RandomState(seed + batch_size)
    seqs = np.zeros(
        (batch_size, DYNAMIC_SEQUENCE_LENGTH, DYNAMIC_INPUT_DIM), dtype=np.float32
    )
    for i in range(batch_size):
        mode = i % 3
        if mode == 0:
            # Right-hand Slot 1 active + motion features
            seqs[i, :, 64:127] = rng.uniform(-0.8, 0.8, (DYNAMIC_SEQUENCE_LENGTH, 63))
            seqs[i, :, 127] = 1.0
            seqs[i, :, 134:140] = rng.uniform(-0.5, 0.5, (DYNAMIC_SEQUENCE_LENGTH, 6))
        elif mode == 1:
            # Left-hand Slot 0 active + motion features
            seqs[i, :, 0:63] = rng.uniform(-0.8, 0.8, (DYNAMIC_SEQUENCE_LENGTH, 63))
            seqs[i, :, 63] = 1.0
            seqs[i, :, 128:134] = rng.uniform(-0.5, 0.5, (DYNAMIC_SEQUENCE_LENGTH, 6))
        else:
            # Idle / empty sequence
            pass
    return seqs


def export_dynamic_and_verify(
    checkpoint_path: Path = Path("data/models/dynamic_jz.pth"),
    onnx_output_path: Path = Path("frontend/public/models/dynamic_jz.onnx"),
    classes_json_path: Path = Path("frontend/public/models/dynamic_jz_classes.json"),
    metrics_path: Optional[Path] = Path("data/models/dynamic_jz_metrics.json"),
    classes: Optional[List[str]] = None,
    tolerance: float = 1e-5,
    batch_sizes: Tuple[int, ...] = (1, 8, 32),
) -> float:
    """
    Export DynamicJZGRU checkpoint to ONNX Opset 17, validate graph structure, assert < 1e-5
    CPU ORT numerical parity across batch sizes (1, 8, 32), and serialize classes JSON.
    """
    checkpoint_path = Path(checkpoint_path)
    onnx_output_path = Path(onnx_output_path)
    classes_json_path = Path(classes_json_path)

    if classes is None:
        if metrics_path is not None and Path(metrics_path).exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                saved_metrics = json.load(f)
                if "classes" in saved_metrics:
                    classes = [str(c) for c in saved_metrics["classes"]]
        if classes is None:
            classes = list(DYNAMIC_CLASSES)

    if classes != DYNAMIC_CLASSES:
        raise ValueError(f"Expected classes {DYNAMIC_CLASSES}, got {classes}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found at {checkpoint_path}")

    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    classes_json_path.parent.mkdir(parents=True, exist_ok=True)

    model = DynamicJZGRU(
        input_dim=DYNAMIC_INPUT_DIM,
        num_classes=len(classes),
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    for param_name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ValueError(f"Non-finite parameter in checkpoint '{param_name}'")

    dummy_input = torch.randn(
        1, DYNAMIC_SEQUENCE_LENGTH, DYNAMIC_INPUT_DIM, dtype=torch.float32
    )

    print(f"Exporting DynamicJZGRU to ONNX Opset 17: {onnx_output_path}")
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

    print("Validating ONNX graph with onnx.checker...")
    onnx_model = onnx.load(str(onnx_output_path))
    onnx.checker.check_model(onnx_model)
    print("ONNX model graph structure is valid.")

    ort_session = ort.InferenceSession(
        str(onnx_output_path), providers=["CPUExecutionProvider"]
    )

    overall_max_diff = 0.0
    for batch_size in batch_sizes:
        test_seqs = generate_dynamic_test_sequences(batch_size=batch_size, seed=42)
        with torch.no_grad():
            torch_out = model(torch.from_numpy(test_seqs)).numpy()
        ort_out = ort_session.run(None, {"input": test_seqs})[0]
        batch_diff = float(np.max(np.abs(torch_out - ort_out)))
        overall_max_diff = max(overall_max_diff, batch_diff)
        print(
            f"  Batch {batch_size:2d} CPU ORT parity max diff: {batch_diff:.2e} (tol < {tolerance})"
        )
        if batch_diff >= tolerance:
            raise ValueError(
                f"PARITY FAILURE at batch={batch_size}: max diff {batch_diff} >= {tolerance}"
            )

    print(f"[PASSED] CPU ORT numerical parity confirmed ({overall_max_diff:.2e} < {tolerance}).")

    with open(classes_json_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    print(f"Wrote {len(classes)}-class metadata to {classes_json_path}")

    return overall_max_diff


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for dynamic ONNX export."""
    parser = argparse.ArgumentParser(
        description="Export PyTorch DynamicJZGRU to ONNX Opset 17 with CPU ORT parity check."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/models/dynamic_jz.pth"),
        help="Path to trained DynamicJZGRU .pth checkpoint",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=Path("data/models/dynamic_jz_metrics.json"),
        help="Path to dynamic training metrics JSON",
    )
    parser.add_argument(
        "--onnx-output",
        type=Path,
        default=Path("frontend/public/models/dynamic_jz.onnx"),
        help="Output path for exported Opset 17 ONNX model",
    )
    parser.add_argument(
        "--classes-output",
        type=Path,
        default=Path("frontend/public/models/dynamic_jz_classes.json"),
        help="Output path for dynamic class names JSON metadata",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Maximum allowable float difference between PyTorch and ONNX Runtime",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> float:
    """CLI entry point for DynamicJZGRU ONNX export and CPU parity verification."""
    args = parse_args(argv)
    return export_dynamic_and_verify(
        checkpoint_path=args.checkpoint,
        metrics_path=args.metrics_path,
        onnx_output_path=args.onnx_output,
        classes_json_path=args.classes_output,
        tolerance=args.tolerance,
    )


if __name__ == "__main__":
    main()
