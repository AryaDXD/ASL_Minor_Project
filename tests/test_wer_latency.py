"""Unit and integration tests for EVAL-02 WER, OOD gating, session scoring, and latency."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.eval.benchmark_latency import (
    benchmark_python_ort_latency,
    benchmark_wasm_latency,
    collect_hardware_metadata,
)
from scripts.eval.evaluate_wer import (
    compute_edit_distance,
    compute_normalized_entropy,
    evaluate_wlasl_wer,
    score_intermediate_session,
)


def test_wer_closed_and_ood_gated() -> None:
    assert compute_edit_distance(["HELLO", "WORLD"], ["HELLO", "WORLD"]) == 0
    assert compute_edit_distance(["HELLO", "WORLD"], ["HELLO"]) == 1
    assert compute_normalized_entropy([1.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-9)

    metrics = evaluate_wlasl_wer()
    assert metrics["num_test_clips"] == 156
    assert metrics["num_ood_clips"] == 60
    assert 0.0 <= metrics["closed_set_wer"] <= 1.0
    assert 0.0 <= metrics["top5_accuracy"] <= 1.0
    assert metrics["closed_set_wer"] == pytest.approx(1.0 - metrics["top1_accuracy"], abs=1e-9)

    for key in ("calibrated", "production_default"):
        gate = metrics["ood_gated"][key]
        assert 0.0 <= gate["id_acceptance_rate"] <= 1.0
        assert 0.0 <= gate["gated_id_wer"] <= 1.0
        assert 0.0 <= gate["ood_rejection_rate"] <= 1.0


def test_session_json_scorer_raw_tokens(tmp_path: Path) -> None:
    session_payload = {
        "schema_version": "1.0",
        "tokens": [
            {
                "id": "tok-1",
                "type": "fingerspell",
                "value": "HELLO",
                "confidence": 0.94,
                "timestamp": 1000,
                "source": "fingerspelling_buffer",
                "edited_by_user": False,
                "original_value": None,
            },
            {
                "id": "tok-2",
                "type": "gloss",
                "value": "BOOK",
                "confidence": 0.88,
                "timestamp": 2500,
                "source": "wlasl100_vocab",
                "edited_by_user": False,
                "original_value": None,
            },
        ],
    }
    session_file = tmp_path / "session.json"
    session_file.write_text(json.dumps(session_payload), encoding="utf-8")

    exact = score_intermediate_session(session_file, "HELLO BOOK")
    assert exact["schema_version"] == "1.0"
    assert exact["raw_tokens"] == ["HELLO", "BOOK"]
    assert exact["wer"] == pytest.approx(0.0, abs=1e-9)
    assert exact["cer"] == pytest.approx(0.0, abs=1e-9)

    partial = score_intermediate_session(session_file, "HELLO APPLE")
    assert partial["word_edits"] == 1
    assert partial["wer"] == pytest.approx(0.5, abs=1e-9)
    assert partial["cer"] > 0.0

    # Extra unknown fields (e.g., LLM-rewritten text) must be rejected by schema_version="1.0" extra="forbid"
    bad_file = tmp_path / "bad_session.json"
    bad_payload = {**session_payload, "interpretation": "Hello, here is a book."}
    bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValidationError):
        score_intermediate_session(bad_file, "HELLO BOOK")


def test_latency_python_ort_and_hardware() -> None:
    hw = collect_hardware_metadata()
    assert hw["cpu_model"]
    assert hw["cpu_cores"] >= 1
    assert hw["ram_gb"] > 0
    assert hw["python_version"]
    assert hw["onnxruntime_version"]

    ort_res = benchmark_python_ort_latency(warmup=5, iterations=20)
    assert ort_res["ort_threads"] == {
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
    }
    models = {m["model"]: m for m in ort_res["models"]}
    assert set(models.keys()) == {"alphabet_mlp", "dynamic_jz", "wlasl100_classifier"}
    for m in models.values():
        assert m["artifact_bytes"] > 0
        assert m["p50_ms"] > 0
        assert m["p95_ms"] >= m["p50_ms"]
        assert m["p99_ms"] >= m["p95_ms"]

    for key in ("normalize_frame", "build_trajectory_tensor", "resample_clip_to_fixed_length"):
        assert ort_res["preprocessing"][key]["p50_ms"] > 0


def test_latency_wasm_runner() -> None:
    wasm_res = benchmark_wasm_latency(warmup=5, iterations=20)
    assert wasm_res["wasm_config"] == {"numThreads": 1, "simd": True}
    models = {m["model"]: m for m in wasm_res["models"]}
    assert set(models.keys()) == {"alphabet_mlp", "dynamic_jz", "wlasl100_classifier"}
    for m in models.values():
        assert m["p50_ms"] > 0
        assert m["p95_ms"] >= m["p50_ms"]
        assert m["p99_ms"] >= m["p95_ms"]
