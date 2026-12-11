"""OpenAI-compatible async HTTPX client for guardrailed ASL interpretation."""

from __future__ import annotations

import json
import os
import re
from typing import Mapping

import httpx
from pydantic import ValidationError

from backend.prompts import (
    MAX_TEMPERATURE,
    SYSTEM_PROMPT,
    build_mock_interpretation,
    build_user_prompt,
)
from backend.schemas import (
    IntermediateRecord,
    InterpretResponse,
    LLMInterpretationPayload,
)

_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class LLMConfigError(Exception):
    """Raised when server-side LLM credentials are missing or invalid (HTTP 503)."""


class LLMUpstreamError(Exception):
    """Raised when the upstream LLM request fails or returns invalid output (HTTP 502)."""


def strip_markdown_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown code fences around JSON output."""
    match = _FENCE_RE.match(raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _parse_clamped_temperature(raw_temp: str | None) -> float:
    if raw_temp is None or not raw_temp.strip():
        return MAX_TEMPERATURE
    try:
        parsed = float(raw_temp)
    except ValueError:
        return MAX_TEMPERATURE
    return max(0.0, min(parsed, MAX_TEMPERATURE))


async def interpret_with_llm(
    record: IntermediateRecord,
    http_client: httpx.AsyncClient,
    env: Mapping[str, str] | None = None,
) -> InterpretResponse:
    """Proxy IntermediateRecord to an OpenAI-compatible LLM or deterministic mock."""
    environ = env if env is not None else os.environ

    mock_mode = environ.get("LLM_MOCK_MODE", "false").strip().lower() == "true"
    if mock_mode:
        mock_payload = build_mock_interpretation(record)
        return InterpretResponse(
            **mock_payload.model_dump(),
            model="mock-asl-interpreter-v1",
            mock_mode=True,
        )

    api_key = environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigError("LLM service is not configured")

    api_base = environ.get("LLM_API_BASE", "https://api.openai.com/v1").strip()
    if not api_base:
        api_base = "https://api.openai.com/v1"
    model = environ.get("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    temperature = _parse_clamped_temperature(environ.get("LLM_TEMPERATURE"))

    request_body = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(record)},
        ],
    }

    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = await http_client.post(
            url,
            json=request_body,
            headers=headers,
            timeout=15.0,
        )
    except httpx.TimeoutException as exc:
        raise LLMUpstreamError("Upstream LLM request timed out") from exc
    except httpx.HTTPError as exc:
        raise LLMUpstreamError("Upstream LLM transport error") from exc

    if response.status_code != 200:
        raise LLMUpstreamError(
            f"Upstream LLM returned HTTP {response.status_code}"
        )

    try:
        outer = response.json()
        raw_content = outer["choices"][0]["message"]["content"]
        if not isinstance(raw_content, str):
            raise ValueError("Missing string message content")
        cleaned = strip_markdown_fences(raw_content)
        parsed_json = json.loads(cleaned)
        payload = LLMInterpretationPayload.model_validate(parsed_json)
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
        ValidationError,
    ) as exc:
        raise LLMUpstreamError("Upstream LLM returned malformed JSON payload") from exc

    return InterpretResponse(
        **payload.model_dump(),
        model=model,
        mock_mode=False,
    )
