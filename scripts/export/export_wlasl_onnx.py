#!/usr/bin/env python3
"""
scripts/export_wlasl_onnx.py
ONNX Opset 17 export for WlaslBiGRU with CPU ORT numerical parity check and class JSON export.

Loads data/models/wlasl100_classifier.pth strictly with weights_only=True (T-04-02),
exports frontend/public/models/wlasl100_classifier.onnx with dynamic batch axis and
Opset 17 (dynamo=False), validates with onnx.checker.check_model, asserts < 1e-5 CPU
ORT parity across batch sizes (1, 4, 8), and writes frontend/public/models/wlasl100_classes.json.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from asl.models.wlasl_classifier import (
    WLASL_INPUT_DIM,
    WLASL_NUM_CLASSES,
    WLASL_SEQUENCE_LENGTH,
    WlaslBiGRU,
)
from scripts.data.prepare_wlasl_data import WLASL100_DEFAULT_GLOSSES


def export_wlasl_to_onnx(
    checkpoint_path: Path = Path("data/models/wlasl100_classifier.pth"),
    onnx_output_path: Path = Path("frontend/public/models/wlasl100_classifier.onnx"),
    classes_json_path: Path = Path("frontend/public/models/wlasl100_classes.json"),
    metrics_path: Optional[Path] = Path("data/models/wlasl100_metrics.json"),
    classes: Optional[List[str]] = None,
    tolerance: float = 1e-5,
    batch_sizes: Tuple[int, ...] = (1, 4, 8),
) -> float:
    """
    Export WlaslBiGRU checkpoint to ONNX Opset 17, validate graph structure, assert < 1e-5
    CPU ORT numerical parity across batch sizes (1, 4, 8), and serialize classes JSON.
    """
    checkpoint_path = Path(checkpoint_path)
    onnx_output_path = Path(onnx_output_path)
    classes_json_path = Path(classes_json_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found at {checkpoint_path}")

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    ckpt_num_classes = int(state_dict["head.3.weight"].shape[0])

    if classes is None:
        if metrics_path is not None and Path(metrics_path).exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                saved_metrics = json.load(f)
                if "classes" in saved_metrics:
                    classes = [str(c) for c in saved_metrics["classes"]]
        if classes is None:
            if ckpt_num_classes == WLASL_NUM_CLASSES:
                classes = list(WLASL100_DEFAULT_GLOSSES)
            else:
                raise ValueError(
                    f"Checkpoint expects {ckpt_num_classes} classes and no metrics/classes metadata was provided"
                )

    if len(classes) != ckpt_num_classes:
        raise ValueError(
            f"Class count mismatch: checkpoint expects {ckpt_num_classes} classes, got {len(classes)}"
        )

    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    classes_json_path.parent.mkdir(parents=True, exist_ok=True)

    model = WlaslBiGRU(
        input_dim=WLASL_INPUT_DIM,
        num_classes=len(classes),
    )
    model.load_state_dict(state_dict)
    model.eval()

    for param_name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ValueError(f"Non-finite parameter in checkpoint '{param_name}'")

    dummy_input = torch.randn(
        1, WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM, dtype=torch.float32
    )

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

    onnx_model = onnx.load(str(onnx_output_path))
    onnx.checker.check_model(onnx_model)

    ort_session = ort.InferenceSession(
        str(onnx_output_path), providers=["CPUExecutionProvider"]
    )

    rng = np.random.RandomState(1337)
    worst_diff = 0.0
    for batch_size in batch_sizes:
        test_x = rng.uniform(
            -1.0, 1.0, size=(batch_size, WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM)
        ).astype(np.float32)
        with torch.no_grad():
            torch_out = model(torch.from_numpy(test_x)).numpy()
        onnx_out = ort_session.run(None, {"input": test_x})[0]
        if onnx_out.shape != (batch_size, len(classes)):
            raise ValueError(
                f"Unexpected ONNX output shape {onnx_out.shape} for batch_size={batch_size}"
            )
        max_diff = float(np.max(np.abs(torch_out - onnx_out)))
        worst_diff = max(worst_diff, max_diff)
        if max_diff >= tolerance:
            raise ValueError(
                f"CPU ORT parity failure for batch_size={batch_size}: "
                f"max_diff={max_diff:.2e} >= {tolerance:.2e}"
            )

    classes_json_path.write_text(json.dumps(classes, indent=2), encoding="utf-8")
    return worst_diff


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Export WlaslBiGRU to ONNX Opset 17.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/models/wlasl100_classifier.pth"),
    )
    parser.add_argument(
        "--onnx-out",
        type=Path,
        default=Path("frontend/public/models/wlasl100_classifier.onnx"),
    )
    parser.add_argument(
        "--classes-out",
        type=Path,
        default=Path("frontend/public/models/wlasl100_classes.json"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("data/models/wlasl100_metrics.json"),
    )
    args = parser.parse_args(argv)

    worst_diff = export_wlasl_to_onnx(
        checkpoint_path=args.checkpoint,
        onnx_output_path=args.onnx_out,
        classes_json_path=args.classes_out,
        metrics_path=args.metrics,
    )
    print(f"Exported {args.onnx_out} (max CPU ORT diff={worst_diff:.2e} < 1e-5)")


if __name__ == "__main__":
    main()
