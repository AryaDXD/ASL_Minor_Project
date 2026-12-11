"""
Automated unit and integration tests for Phase 06 EVAL-01 evaluation pipeline.
"""

from pathlib import Path
import numpy as np

from scripts.eval.evaluate_baselines import evaluate_classical_baselines
from scripts.eval.evaluate_models import evaluate_all_models


def test_eval_models_metrics_and_parity(tmp_path: Path) -> None:
    """Verify ONNX scoring, PyTorch cross-check parity, and PNG heatmap generation."""
    results = evaluate_all_models(output_figures_dir=tmp_path)

    for model_key, expected_classes, expected_png in [
        ("alphabet_mlp", 25, "alphabet_confusion_matrix.png"),
        ("dynamic_jz", 3, "dynamic_jz_confusion_matrix.png"),
        ("wlasl100_classifier", 100, "wlasl100_confusion_matrix.png"),
    ]:
        assert model_key in results
        metrics = results[model_key]
        for field in (
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "accuracy",
            "num_samples",
            "num_classes",
            "confusion_matrix",
            "pytorch_crosscheck",
        ):
            assert field in metrics

        assert metrics["num_classes"] == expected_classes
        assert metrics["num_samples"] > 0
        assert 0.0 <= metrics["macro_precision"] <= 1.0
        assert 0.0 <= metrics["macro_recall"] <= 1.0
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        assert 0.0 <= metrics["accuracy"] <= 1.0

        crosscheck = metrics["pytorch_crosscheck"]
        assert crosscheck["max_abs_logit_diff"] < 1e-4
        assert crosscheck["top1_agreement_rate"] >= 0.999

        png_path = tmp_path / expected_png
        assert png_path.exists()
        assert png_path.stat().st_size > 0


def test_eval_models_wlasl_100x100_and_top15(tmp_path: Path) -> None:
    """Verify WLASL100 100x100 confusion matrix shape and ranked Top-15 confused pairs."""
    results = evaluate_all_models(output_figures_dir=tmp_path)
    wlasl = results["wlasl100_classifier"]

    cm = np.asarray(wlasl["confusion_matrix"])
    assert cm.shape == (100, 100)

    top_pairs = wlasl["top_confused_pairs"]
    assert 0 < len(top_pairs) <= 15

    counts = [entry["count"] for entry in top_pairs]
    assert counts == sorted(counts, reverse=True)
    for entry in top_pairs:
        assert entry["count"] > 0
        assert entry["true_class"] != entry["pred_class"]


def test_baselines_svm_and_rf() -> None:
    """Verify LinearSVC and RandomForestClassifier classical baselines on alphabet splits."""
    results = evaluate_classical_baselines()

    for key in ("linear_svm", "random_forest"):
        assert key in results
        metrics = results[key]
        for metric_name in ("macro_precision", "macro_recall", "macro_f1", "accuracy"):
            assert 0.0 < metrics[metric_name] <= 1.0
        assert metrics["fit_seconds"] > 0.0
        assert metrics["predict_seconds"] >= 0.0

