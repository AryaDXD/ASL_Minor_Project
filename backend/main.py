"""FastAPI application entrypoint for ASL Interpreter LLM proxy."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.llm_client import LLMConfigError, LLMUpstreamError, interpret_with_llm
from backend.rate_limit import SlidingWindowRateLimiter
from backend.schemas import IntermediateRecord, InterpretResponse

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
load_dotenv(override=False)

logger = logging.getLogger("asl.backend")

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _parse_allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins if "*" not in origins and origins else list(DEFAULT_ALLOWED_ORIGINS)


def _parse_positive_int(env_key: str, default: int) -> int:
    raw = os.environ.get(env_key, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


rate_limiter = SlidingWindowRateLimiter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage shared async HTTPX client across application lifespan."""
    rate_limiter.reset()
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
        app.state.http_client = client
        yield


app = FastAPI(title="ASL Interpreter API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/api/v1/health")
async def health_check() -> dict[str, str]:
    """Basic liveness endpoint."""
    return {"status": "ok"}


@app.post("/api/v1/interpret", response_model=InterpretResponse)
async def interpret_endpoint(
    record: IntermediateRecord,
    request: Request,
) -> InterpretResponse:
    """Validate IntermediateRecord v1.0, enforce rate limit, and proxy to LLM."""
    started = time.monotonic()
    client_ip = request.client.host if request.client else "unknown"
    max_requests = _parse_positive_int("RATE_LIMIT_REQUESTS", 20)
    window_seconds = _parse_positive_int("RATE_LIMIT_WINDOW_SECONDS", 60)

    status_code = 500
    mock_mode = os.environ.get("LLM_MOCK_MODE", "false").strip().lower() == "true"

    try:
        if not rate_limiter.is_allowed(
            client_ip,
            max_requests=max_requests,
            window_seconds=window_seconds,
        ):
            status_code = 429
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before retrying.",
            )

        result = await interpret_with_llm(record, request.app.state.http_client)
        status_code = 200
        mock_mode = result.mock_mode
        return result
    except LLMConfigError as exc:
        status_code = 503
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMUpstreamError as exc:
        status_code = 502
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        latency_ms = (time.monotonic() - started) * 1000.0
        logger.info(
            "interpret status=%d latency_ms=%.2f token_count=%d mock_mode=%s",
            status_code,
            latency_ms,
            len(record.tokens),
            mock_mode,
        )
