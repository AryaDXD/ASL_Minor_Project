"""Tests for FastAPI backend IntermediateRecord v1.0 & guardrailed LLM interpretation."""

from __future__ import annotations

import json
import logging

import httpx
from fastapi.testclient import TestClient

from backend.main import app, rate_limiter
from backend.prompts import MAX_TEMPERATURE, SYSTEM_PROMPT


def _sample_payload() -> dict:
    return {
        "schema_version": "1.0",
        "tokens": [
            {
                "id": "tok-1",
                "type": "gloss",
                "value": "HELLO",
                "confidence": 0.92,
                "timestamp": 1700000000000,
                "source": "wlasl100_vocab",
            },
            {
                "id": "tok-2",
                "type": "fingerspell",
                "value": "ALEX",
                "confidence": 0.62,
                "timestamp": 1700000001000,
                "source": "fingerspelling_buffer",
                "letter_confidences": [0.9, 0.85, 0.62, 0.88],
            },
        ],
    }


def test_tracer_mock_mode_returns_200(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MOCK_MODE", "true")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with TestClient(app) as client:
        resp = client.post("/api/v1/interpret", json=_sample_payload())

    assert resp.status_code == 200
    data = resp.json()
    assert data["mock_mode"] is True
    assert data["model"] == "mock-asl-interpreter-v1"
    assert "Hello" in data["interpretation"]
    assert "ALEX" in data["low_confidence_tokens"]
    assert data["clarification_question"] is not None
    assert len(data["ambiguity_notes"]) == 1


def test_mock_mode_skips_edited_by_user_low_confidence_flag(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MOCK_MODE", "true")
    payload = {
        "schema_version": "1.0",
        "tokens": [
            {
                "id": "tok-1",
                "type": "fingerspell",
                "value": "ALEX",
                "confidence": 1.0,
                "timestamp": 1700000000000,
                "source": "fingerspelling_buffer",
                "edited_by_user": True,
                "original_value": "ALEZ",
            },
            {
                "id": "tok-2",
                "type": "gloss",
                "value": "MEET",
                "confidence": 0.65,
                "timestamp": 1700000001000,
                "source": "wlasl100_vocab",
                "edited_by_user": False,
            },
        ],
    }

    with TestClient(app) as client:
        resp = client.post("/api/v1/interpret", json=payload)

    assert resp.status_code == 200
    data = resp.json()
    assert data["low_confidence_tokens"] == ["MEET"]


def test_tracer_unconfigured_returns_503(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MOCK_MODE", "false")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with TestClient(app) as client:
        resp = client.post("/api/v1/interpret", json=_sample_payload())

    assert resp.status_code == 503
    assert "LLM_API_KEY" not in resp.text


def test_outbound_llm_enforces_temperature_and_parses_fenced_json(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MOCK_MODE", "false")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret-key-999")
    monkeypatch.setenv("LLM_API_BASE", "https://llm.example.test/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model-v1")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.95")

    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("Authorization"),
                "body": body,
            }
        )
        fenced_json = (
            "```json\n"
            + json.dumps(
                {
                    "interpretation": "Hello, Alex.",
                    "ambiguity_notes": ["'ALEX' had low confidence (0.62)."],
                    "clarification_question": "Did you spell 'ALEX'?",
                    "low_confidence_tokens": ["ALEX"],
                }
            )
            + "\n```"
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": fenced_json}}]},
        )

    transport = httpx.MockTransport(handler)
    with TestClient(app) as client:
        app.state.http_client = httpx.AsyncClient(
            transport=transport, timeout=httpx.Timeout(15.0)
        )
        resp = client.post("/api/v1/interpret", json=_sample_payload())

    assert resp.status_code == 200
    data = resp.json()
    assert data["interpretation"] == "Hello, Alex."
    assert data["low_confidence_tokens"] == ["ALEX"]
    assert data["model"] == "test-model-v1"
    assert data["mock_mode"] is False

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["url"] == "https://llm.example.test/v1/chat/completions"
    assert req["auth"] == "Bearer sk-test-secret-key-999"
    assert req["body"]["temperature"] <= MAX_TEMPERATURE
    assert req["body"]["messages"][0]["content"] == SYSTEM_PROMPT
    assert "LOW_CONFIDENCE" in req["body"]["messages"][1]["content"]
    assert "ALEX" in req["body"]["messages"][1]["content"]


def test_upstream_timeout_and_bad_json_return_502_without_key_leak(monkeypatch) -> None:
    secret_key = "sk-super-secret-do-not-leak"
    monkeypatch.setenv("LLM_MOCK_MODE", "false")
    monkeypatch.setenv("LLM_API_KEY", secret_key)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with TestClient(app) as client:
        app.state.http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(timeout_handler),
            timeout=httpx.Timeout(15.0),
        )
        resp = client.post("/api/v1/interpret", json=_sample_payload())

    assert resp.status_code == 502
    assert secret_key not in resp.text

    def non_200_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"Upstream error with {secret_key}")

    with TestClient(app) as client:
        app.state.http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(non_200_handler),
            timeout=httpx.Timeout(15.0),
        )
        resp = client.post("/api/v1/interpret", json=_sample_payload())

    assert resp.status_code == 502
    assert secret_key not in resp.text

    def invalid_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not valid json {{"}}]},
        )

    with TestClient(app) as client:
        app.state.http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(invalid_json_handler),
            timeout=httpx.Timeout(15.0),
        )
        resp = client.post("/api/v1/interpret", json=_sample_payload())

    assert resp.status_code == 502
    assert secret_key not in resp.text


def test_pydantic_bounds_reject_invalid_payloads_with_422(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MOCK_MODE", "true")

    with TestClient(app) as client:
        # 1. Invalid schema_version
        bad_ver = _sample_payload()
        bad_ver["schema_version"] = "2.0"
        assert client.post("/api/v1/interpret", json=bad_ver).status_code == 422

        # 2. Empty tokens list
        empty_tokens = {"schema_version": "1.0", "tokens": []}
        assert client.post("/api/v1/interpret", json=empty_tokens).status_code == 422

        # 3. > 50 tokens
        too_many = {
            "schema_version": "1.0",
            "tokens": [
                {
                    "id": f"tok-{i}",
                    "type": "gloss",
                    "value": "BOOK",
                    "confidence": 0.9,
                    "timestamp": 1700000000000 + i,
                    "source": "wlasl100_vocab",
                }
                for i in range(51)
            ],
        }
        assert client.post("/api/v1/interpret", json=too_many).status_code == 422

        # 4. > 64 char token value
        long_value = _sample_payload()
        long_value["tokens"][0]["value"] = "A" * 65
        assert client.post("/api/v1/interpret", json=long_value).status_code == 422

        # 5. Whitespace-only token value
        blank_value = _sample_payload()
        blank_value["tokens"][0]["value"] = "   "
        assert client.post("/api/v1/interpret", json=blank_value).status_code == 422

        # 6. Extra field (extra="forbid")
        extra_field = _sample_payload()
        extra_field["unexpected"] = "nope"
        assert client.post("/api/v1/interpret", json=extra_field).status_code == 422

        # 7. edited_by_user=True with confidence != 1.0
        bad_edit = _sample_payload()
        bad_edit["tokens"][0]["edited_by_user"] = True
        bad_edit["tokens"][0]["confidence"] = 0.8
        assert client.post("/api/v1/interpret", json=bad_edit).status_code == 422


def test_rate_limit_returns_429_when_exceeded(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MOCK_MODE", "true")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
    rate_limiter.reset()

    with TestClient(app) as client:
        r1 = client.post("/api/v1/interpret", json=_sample_payload())
        r2 = client.post("/api/v1/interpret", json=_sample_payload())
        r3 = client.post("/api/v1/interpret", json=_sample_payload())

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429


def test_zero_content_logging(monkeypatch, caplog) -> None:
    monkeypatch.setenv("LLM_MOCK_MODE", "true")
    sentinel = "SECRET_SIGN_GLOSS"
    payload = {
        "schema_version": "1.0",
        "tokens": [
            {
                "id": "tok-secret",
                "type": "gloss",
                "value": sentinel,
                "confidence": 1.0,
                "timestamp": 1700000000000,
                "source": "wlasl100_vocab",
                "edited_by_user": True,
                "original_value": "RAW_SECRET_GLOSS",
            }
        ],
    }

    with caplog.at_level(logging.INFO, logger="asl.backend"):
        with TestClient(app) as client:
            resp = client.post("/api/v1/interpret", json=payload)

    assert resp.status_code == 200
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert sentinel not in combined_logs
    assert "RAW_SECRET_GLOSS" not in combined_logs
    assert "status=200" in combined_logs
    assert "token_count=1" in combined_logs
    assert "latency_ms=" in combined_logs


def test_cors_allowlist() -> None:
    with TestClient(app) as client:
        allowed = client.options(
            "/api/v1/interpret",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

        disallowed = client.options(
            "/api/v1/interpret",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in disallowed.headers
