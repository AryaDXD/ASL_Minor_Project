"""Unit and integration tests for EVAL-02 WER, OOD gating, session scoring, and latency."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.evaluate_wer import (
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
