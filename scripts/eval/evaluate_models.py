#!/usr/bin/env python3
"""
scripts/evaluate_models.py
Single-threaded ONNX Runtime CPU evaluation, PyTorch checkpoint cross-checking,
Top-15 confused class pair extraction, and matplotlib confusion matrix rendering (EVAL-01).
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from asl.models.alphabet_mlp import INPUT_DIM, AlphabetMLP
from asl.models.dynamic_jz import DYNAMIC_INPUT_DIM, DynamicJZGRU
from asl.models.wlasl_classifier import WLASL_INPUT_DIM, WlaslBiGRU


def create_single_thread_ort_session(onnx_path: Path) -> ort.InferenceSession:
    """Create a deterministic single-threaded CPU ONNX Runtime InferenceSession."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def score_onnx_model(
    onnx_path: Path,
    features: np.ndarray,
    labels: np.ndarray,
    classes: Sequence[str],
    batch_size: int = 1,
) -> Dict[str, Any]:
    """Score an exported ONNX model on features/labels using single-thread CPU ORT."""
    session = create_single_thread_ort_session(onnx_path)
    input_name = session.get_inputs()[0].name
    x = np.asarray(features, dtype=np.float32)
    y_true = np.asarray(labels, dtype=np.int64)

    logit_chunks: List[np.ndarray] = []
    num_samples = x.shape[0]
    if num_samples == 0:
        raise ValueError(f"Cannot score ONNX model {onnx_path} on empty feature array")
    for start in range(0, num_samples, batch_size):
        batch = x[start : start + batch_size]
        outputs = session.run(None, {input_name: batch})
        logit_chunks.append(np.asarray(outputs[0], dtype=np.float32))

    logits = np.concatenate(logit_chunks, axis=0)
    y_pred = np.argmax(logits, axis=1)

    label_ids = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    return {
        "logits": logits,
        "y_pred": y_pred,
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "num_samples": int(num_samples),
        "num_classes": int(len(classes)),
        "confusion_matrix": cm.tolist(),
    }


def crosscheck_pytorch_model(
    model: torch.nn.Module,
    checkpoint_path: Path,
    features: np.ndarray,
    onnx_logits: np.ndarray,
) -> Dict[str, float]:
    """Compare PyTorch checkpoint forward logits against ONNX Runtime logits."""
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        x_tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
        pt_logits = model(x_tensor).cpu().numpy()

    max_abs_diff = float(np.max(np.abs(pt_logits - onnx_logits)))
    pt_preds = np.argmax(pt_logits, axis=1)
    onnx_preds = np.argmax(onnx_logits, axis=1)
    top1_agreement = float(np.mean(pt_preds == onnx_preds))

    return {
        "max_abs_logit_diff": max_abs_diff,
        "top1_agreement_rate": top1_agreement,
    }


def compute_top_confused_pairs(
    cm: np.ndarray | Sequence[Sequence[int]],
    classes: Sequence[str],
    top_k: int = 15,
) -> List[Dict[str, Any]]:
    """Extract top-K off-diagonal confused (true_class, pred_class, count) entries."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    pairs: List[Dict[str, Any]] = []
    num_classes = len(classes)

    for i in range(num_classes):
        for j in range(num_classes):
            if i == j:
                continue
            count = int(cm_arr[i, j])
            if count > 0:
                pairs.append(
                    {
                        "true_idx": i,
                        "pred_idx": j,
                        "true_class": str(classes[i]),
                        "pred_class": str(classes[j]),
                        "count": count,
                    }
                )

    pairs.sort(key=lambda item: (-item["count"], item["true_class"], item["pred_class"]))
    return pairs[:top_k]


def plot_confusion_matrix(
    cm: np.ndarray | Sequence[Sequence[int]],
    classes: Sequence[str],
    title: str,
    output_path: Path,
    normalize: bool = True,
) -> Path:
    """Render a confusion matrix heatmap to a PNG file using headless matplotlib."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm, dtype=np.float64)
    num_classes = len(classes)

    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        plot_data = np.divide(
            cm_arr,
            row_sums,
            out=np.zeros_like(cm_arr, dtype=np.float64),
            where=row_sums != 0,
        )
        vmin, vmax = 0.0, 1.0
    else:
        plot_data = cm_arr
        vmin, vmax = 0.0, float(np.max(cm_arr)) if cm_arr.size > 0 else 1.0

    if num_classes <= 5:
        figsize = (6.0, 5.0)
    elif num_classes <= 30:
        figsize = (11.5, 9.5)
    else:
        figsize = (14.0, 12.0)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(plot_data, interpolation="nearest", cmap="Blues", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label", fontsize=10)

    if num_classes <= 30:
        ticks = list(range(num_classes))
        tick_labels = [str(classes[i]) for i in ticks]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(tick_labels, fontsize=8)

        thresh = (vmax + vmin) / 2.0
        annot_size = 10 if num_classes <= 5 else 6
        for i in range(num_classes):
            for j in range(num_classes):
                val = plot_data[i, j]
                text = f"{val:.2f}" if normalize else f"{int(val)}"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=annot_size,
                    color="white" if val > thresh else "black",
                )
    else:
        step = 5
        ticks = list(range(0, num_classes, step))
        tick_labels = [f"{i}:{classes[i]}" for i in ticks]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(tick_labels, rotation=90, ha="center", fontsize=6)
        ax.set_yticklabels(tick_labels, fontsize=6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _load_json_classes(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [str(c) for c in json.load(f)]


def _load_npz_features_labels(path: Path) -> tuple[np.ndarray, np.ndarray, List[str]]:
    with np.load(path, allow_pickle=False) as data:
        features = np.asarray(data["features"], dtype=np.float32)
        labels = np.asarray(data["labels"], dtype=np.int64)
        classes = [str(c) for c in data["classes"]]
    return features, labels, classes


def evaluate_all_models(output_figures_dir: Path = _PROJECT_ROOT / "reports/figures") -> Dict[str, Any]:
    """Evaluate all 3 deployed ONNX models, cross-check PyTorch, and render heatmaps."""
    output_figures_dir = Path(output_figures_dir)
    output_figures_dir.mkdir(parents=True, exist_ok=True)

    model_specs = [
        {
            "key": "alphabet_mlp",
            "onnx_path": _PROJECT_ROOT / "frontend/public/models/alphabet_mlp.onnx",
            "classes_path": _PROJECT_ROOT / "frontend/public/models/alphabet_classes.json",
            "test_npz": _PROJECT_ROOT / "data/features/alphabet_test.npz",
            "checkpoint_path": _PROJECT_ROOT / "data/models/alphabet_mlp.pth",
            "batch_size": 256,
            "figure_name": "alphabet_confusion_matrix.png",
            "title": "AlphabetMLP (25 Static Classes) Confusion Matrix",
            "model_factory": lambda n: AlphabetMLP(input_dim=INPUT_DIM, num_classes=n),
        },
        {
            "key": "dynamic_jz",
            "onnx_path": _PROJECT_ROOT / "frontend/public/models/dynamic_jz.onnx",
            "classes_path": _PROJECT_ROOT / "frontend/public/models/dynamic_jz_classes.json",
            "test_npz": _PROJECT_ROOT / "data/features/dynamic_test.npz",
            "checkpoint_path": _PROJECT_ROOT / "data/models/dynamic_jz.pth",
            "batch_size": 1,
            "figure_name": "dynamic_jz_confusion_matrix.png",
            "title": "DynamicJZGRU (J / Z / Non-Dynamic) Confusion Matrix",
            "model_factory": lambda n: DynamicJZGRU(input_dim=DYNAMIC_INPUT_DIM, num_classes=n),
        },
        {
            "key": "wlasl100_classifier",
            "onnx_path": _PROJECT_ROOT / "frontend/public/models/wlasl100_classifier.onnx",
            "classes_path": _PROJECT_ROOT / "frontend/public/models/wlasl100_classes.json",
            "test_npz": _PROJECT_ROOT / "data/features/wlasl100/test.npz",
            "checkpoint_path": _PROJECT_ROOT / "data/models/wlasl100_classifier.pth",
            "batch_size": 1,
            "figure_name": "wlasl100_confusion_matrix.png",
            "title": "WlaslBiGRU (WLASL100 Held-Out Test) Confusion Matrix",
            "model_factory": lambda n: WlaslBiGRU(input_dim=WLASL_INPUT_DIM, num_classes=n),
        },
    ]

    results: Dict[str, Any] = {}
    for spec in model_specs:
        classes = _load_json_classes(spec["classes_path"])
        features, labels, npz_classes = _load_npz_features_labels(spec["test_npz"])
        if classes != npz_classes:
            raise ValueError(
                f"Class list mismatch between {spec['classes_path']} and {spec['test_npz']}"
            )

        scored = score_onnx_model(
            onnx_path=spec["onnx_path"],
            features=features,
            labels=labels,
            classes=classes,
            batch_size=spec["batch_size"],
        )

        pt_model = spec["model_factory"](len(classes))
        crosscheck = crosscheck_pytorch_model(
            model=pt_model,
            checkpoint_path=spec["checkpoint_path"],
            features=features,
            onnx_logits=scored["logits"],
        )

        top_pairs = compute_top_confused_pairs(scored["confusion_matrix"], classes, top_k=15)
        figure_path = plot_confusion_matrix(
            cm=scored["confusion_matrix"],
            classes=classes,
            title=spec["title"],
            output_path=output_figures_dir / spec["figure_name"],
            normalize=True,
        )

        results[spec["key"]] = {
            "macro_precision": scored["macro_precision"],
            "macro_recall": scored["macro_recall"],
            "macro_f1": scored["macro_f1"],
            "accuracy": scored["accuracy"],
            "num_samples": scored["num_samples"],
            "num_classes": scored["num_classes"],
            "classes": classes,
            "confusion_matrix": scored["confusion_matrix"],
            "top_confused_pairs": top_pairs,
            "pytorch_crosscheck": crosscheck,
            "figure_path": str(figure_path),
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate deployed ONNX models with PyTorch cross-check and heatmaps."
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Output directory for confusion matrix PNG heatmaps.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write machine-readable evaluation metrics JSON.",
    )
    args = parser.parse_args()

    results = evaluate_all_models(output_figures_dir=args.figures_dir)

    for key, m in results.items():
        cc = m["pytorch_crosscheck"]
        print(
            f"[{key}] N={m['num_samples']} C={m['num_classes']} | "
            f"Macro-P={m['macro_precision']:.4f} Macro-R={m['macro_recall']:.4f} "
            f"Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} | "
            f"PT-diff={cc['max_abs_logit_diff']:.2e} Top1-Agree={cc['top1_agreement_rate']:.4f}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved evaluation metrics to {args.output_json}")


if __name__ == "__main__":
    main()
