"""Automated tests for dataset audit, DATASET_CARD.md completeness, and evaluate_all.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.data.audit_datasets import (
    audit_all_datasets,
    audit_wlasl_signer_disjointness,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_audit_datasets_zero_leakage() -> None:
    """Verify CSV split counts, NPZ feature counts, and zero WLASL100 signer-ID overlap."""
    summary = audit_all_datasets(REPO_ROOT / "data")

    assert summary["csv_splits"]["splits"]["train"]["rows"] == 156132
    assert summary["csv_splits"]["splits"]["val"]["rows"] == 32536
    assert summary["csv_splits"]["splits"]["test"]["rows"] == 34406
    assert summary["csv_splits"]["filepath_overlaps"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    assert summary["alphabet"]["num_classes"] == 25
    assert summary["alphabet"]["splits"]["train"]["samples"] == 21000
    assert summary["alphabet"]["splits"]["val"]["samples"] == 4500
    assert summary["alphabet"]["splits"]["test"]["samples"] == 4500

    assert summary["dynamic_jz"]["num_classes"] == 3
    assert summary["dynamic_jz"]["splits"]["train"]["samples"] == 9436
    assert summary["dynamic_jz"]["splits"]["val"]["samples"] == 2021
    assert summary["dynamic_jz"]["splits"]["test"]["samples"] == 2024
    assert summary["dynamic_jz"]["splits"]["test"]["sample_tags"]["recorded"] == 9

    wlasl = summary["wlasl100"]
    assert wlasl["num_classes"] == 100
    assert wlasl["splits"]["train"]["samples"] == 1116
    assert wlasl["splits"]["val"]["samples"] == 299
    assert wlasl["splits"]["test"]["samples"] == 156
    assert wlasl["splits"]["test"]["covered_classes"] == 86
    assert wlasl["ood_val"]["samples"] == 60
    assert wlasl["unique_signers"] == {
        "train": 44,
        "val": 10,
        "test": 10,
        "total": 64,
    }
    assert wlasl["signer_overlaps"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    # Verify signer-ID overlap raises ValueError (python -O safe)
    with pytest.raises(ValueError, match="signer-ID leakage"):
        audit_wlasl_signer_disjointness(
            ["s1", "s2"],
            ["s3"],
            ["s2", "s4"],
        )


def test_dataset_card_completeness() -> None:
    """Verify DATASET_CARD.md documents all 3 datasets, citations, counts, and honesty caveats."""
    card_path = REPO_ROOT / "DATASET_CARD.md"
    assert card_path.exists(), "DATASET_CARD.md must exist at repository root"

    text = card_path.read_text(encoding="utf-8")
    required_fragments = [
        "Kaggle ASL Alphabet",
        "https://www.kaggle.com/datasets/grassknoted/asl-alphabet",
        "Phase 3 Dynamic J/Z",
        "WLASL100",
        "https://dxli94.github.io/WLASL/",
        "C-UDA",
        "li2020word",
        "21,000",
        "4,500",
        "9,436",
        "2,021",
        "2,024",
        "1,116",
        "299",
        "156",
        "86/100",
        "60",
        "Academic Honesty Caveat",
        "GroupShuffleSplit",
    ]
    for fragment in required_fragments:
        assert fragment in text, f"Missing expected fragment in DATASET_CARD.md: {fragment}"

    # T-06-06: No absolute user home paths
    assert "/home/" not in text
    assert "/Users/" not in text


def test_evaluate_all_cli_and_reports() -> None:
    """Verify reports/eval_metrics.json, EVALUATION_REPORT.md, and all 3 PNGs exist and match schema."""
    reports_dir = REPO_ROOT / "reports"
    metrics_path = reports_dir / "eval_metrics.json"
    report_path = reports_dir / "EVALUATION_REPORT.md"
    figures_dir = reports_dir / "figures"

    assert metrics_path.exists(), "reports/eval_metrics.json must exist"
    assert report_path.exists(), "reports/EVALUATION_REPORT.md must exist"
    for png_name in (
        "alphabet_confusion_matrix.png",
        "dynamic_jz_confusion_matrix.png",
        "wlasl100_confusion_matrix.png",
    ):
        png_path = figures_dir / png_name
        assert png_path.exists() and png_path.stat().st_size > 1024, f"Missing or empty PNG: {png_path}"

    raw_metrics = metrics_path.read_text(encoding="utf-8")
    assert "/home/" not in raw_metrics
    assert "/Users/" not in raw_metrics

    data = json.loads(raw_metrics)
    for key in (
        "generated_at",
        "eval_models",
        "baselines",
        "cer_benchmark",
        "wer_benchmark",
        "latency_benchmark",
        "dataset_audit",
    ):
        assert key in data, f"Missing top-level key in eval_metrics.json: {key}"

    assert data["eval_models"]["alphabet_mlp"]["num_classes"] == 25
    assert data["eval_models"]["dynamic_jz"]["num_classes"] == 3
    assert data["eval_models"]["wlasl100_classifier"]["num_classes"] == 100
    assert len(data["eval_models"]["wlasl100_classifier"]["top_confused_pairs"]) == 15
    assert data["cer_benchmark"]["totalWords"] == 50
    assert data["wer_benchmark"]["num_test_clips"] == 156
    assert data["latency_benchmark"]["python_ort"]["ort_threads"]["intra_op_num_threads"] == 1
    assert data["latency_benchmark"]["wasm_ort"]["wasm_config"]["numThreads"] == 1

    report_md = report_path.read_text(encoding="utf-8")
    assert "/home/" not in report_md
    assert "Top-15 Confused Class Pairs" in report_md
    assert "LinearSVC" in report_md
    assert "SequenceDecoder" in report_md
    assert "OOD-Gated" in report_md
    assert "Node `onnxruntime-web` WASM" in report_md

