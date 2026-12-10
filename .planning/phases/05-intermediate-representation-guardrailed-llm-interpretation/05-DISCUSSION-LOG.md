# Phase 5: Intermediate Representation & Guardrailed LLM Interpretation - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-11
**Phase:** 5-Intermediate Representation & Guardrailed LLM Interpretation
**Areas discussed:** Token Stream & JSON, FastAPI & LLM Provider, Guardrails & Interpretation UI, Web Speech TTS, Privacy Audit Boundary, Few-Shot Prompt & Confidence Thresholds, Backend Structure & Dev Runner

---

## Token Stream & JSON (INT-01, INT-02)

### Q1: Combining fingerspelling and vocabulary outputs
| Option | Description | Selected |
|--------|-------------|----------|
| Unified mixed stream | Users can append fingerspelled words and vocabulary glosses into one ordered token list for translation | ✓ |
| Separate per-mode records | Fingerspelling translates its buffer and Vocabulary translates its gloss chips independently | |
| You decide | Choose the cleanest representation for INT-01/INT-02 | |

### Q2: How fingerspelled words enter the unified token stream
| Option | Description | Selected |
|--------|-------------|----------|
| Explicit 'Add Word' from buffer + auto-append accepted glosses | Keep letter-by-letter editing in FingerspellingBuffer, then push the finalized word (with per-letter confidences & timestamp) to the token stream | ✓ |
| Auto-sync every committed letter immediately | Every letter commit updates the unified token stream in real time alongside vocabulary glosses | |
| You decide | Pick the smoothest workflow for mixed fingerspelling + glosses | |

### Q3: Token Stream Review Panel editing & inspection actions
| Option | Description | Selected |
|--------|-------------|----------|
| Full token review | Delete, inline edit, move left/right, clear + toggleable raw JSON inspector | ✓ |
| Simple chip list | Delete & clear only + raw JSON inspector | |
| You decide | Standard INT-02 review controls | |

### Q4: User edit provenance in intermediate JSON
| Option | Description | Selected |
|--------|-------------|----------|
| Preserve CV provenance | Set `edited_by_user: true` and keep `original_value` alongside the edited value (`confidence = 1.0` for user-confirmed text) | ✓ |
| Overwrite in place | Update value and set confidence to 1.0 without extra provenance fields | |
| You decide | Standardize schema fields during planning | |

---

## FastAPI & LLM Provider (LLM-01)

### Q1: LLM provider interface
| Option | Description | Selected |
|--------|-------------|----------|
| OpenAI-compatible HTTPX adapter | Configurable `LLM_API_BASE` / `LLM_API_KEY` / `LLM_MODEL` supporting OpenAI, Gemini OpenAI-compat, and local Ollama/vLLM | ✓ |
| Native Google Gemini + OpenAI-compatible dual adapter | Explicit provider switch in `.env` | |
| You decide | Pick the cleanest provider-agnostic HTTPX interface | |

### Q2: Behavior when `LLM_API_KEY` is unconfigured
| Option | Description | Selected |
|--------|-------------|----------|
| Explicit 503 error by default + opt-in `LLM_MOCK_MODE=true` | Fails honestly when unconfigured while allowing offline E2E demos when explicitly enabled | ✓ |
| Strict 503 error whenever `LLM_API_KEY` is missing | No mock fallback mode | |
| You decide | Standardize unconfigured-key behavior | |

### Q3: Frontend-to-FastAPI routing
| Option | Description | Selected |
|--------|-------------|----------|
| Vite `/api` proxy + configurable `VITE_API_BASE_URL` | Same-origin `/api/v1/interpret` in dev/prod with strict CORS allowlist on FastAPI | ✓ |
| Direct `localhost:8000` URL | Browser calls backend port directly with CORS enabled | |
| You decide | Standard Vite + FastAPI integration | |

### Q4: Backend security, rate-limit, and logging guardrails
| Option | Description | Selected |
|--------|-------------|----------|
| Strict Pydantic bounds + per-IP rate limit + zero-content logging | Caps token count/length, enforces 15s timeout, and avoids logging user sign text | ✓ |
| Basic Pydantic validation only | Defer rate limiting and log redaction | |
| You decide | Standard FastAPI security guardrails | |

---

## Guardrails & Interpretation UI (LLM-02, LLM-03)

### Q1: Structured LLM response fields
| Option | Description | Selected |
|--------|-------------|----------|
| Structured JSON output | `interpretation` + `ambiguity_notes` + `clarification_question` + `low_confidence_tokens` | ✓ |
| Plain English string + static AI Interpretation badge | Simpler response without structured ambiguity fields | |
| You decide | Pick the best guardrail output contract | |

### Q2: Dashboard placement in `App.tsx`
| Option | Description | Selected |
|--------|-------------|----------|
| Full-width side-by-side panel below camera/recognition row | Raw Recognized Tokens on the left, AI Interpretation on the right (`LLM-03`) | ✓ |
| Stacked inside right sidebar (`lg:col-span-5`) | Keeps everything in a single right column but narrower | |
| You decide | Pick the cleanest dashboard placement | |

### Q3: Interpretation trigger & staleness sync
| Option | Description | Selected |
|--------|-------------|----------|
| Explicit `'Interpret with AI'` button + stale-result indicator | Only sends tokens when user clicks Interpret, and flags output as outdated if tokens are edited afterward | ✓ |
| Auto-interpret on every token change | Automatically calls backend after each new gloss or edit | |
| You decide | Standardize trigger & staleness behavior | |

### Q4: Visual separation of AI Interpretation from CV tokens
| Option | Description | Selected |
|--------|-------------|----------|
| Distinct `'AI Interpretation'` badge + model/mock indicator + disclaimer & Copy button | Clearly separates CV facts from LLM output per `LLM-03` | ✓ |
| Minimal `'AI Interpretation'` text label only | No provider indicator or copy action | |
| You decide | Standardize `LLM-03` labeling | |

---

## Web Speech TTS (TTS-01)

### Q1: Playback controls
| Option | Description | Selected |
|--------|-------------|----------|
| Play / Stop toggle + speech rate selector (`0.8x` / `1.0x` / `1.2x`) | Clean accessibility controls using default English voice | ✓ |
| Play / Stop button only | Fixed 1.0x rate, minimal UI | |
| Full voice picker + rate/pitch sliders | Advanced speech customization | |

### Q2: Unsupported browser handling & cleanup
| Option | Description | Selected |
|--------|-------------|----------|
| Disable Speak button with `'Unavailable in this browser'` hint + auto-cancel on unmount/re-interpret | Graceful fallback and clean utterance lifecycle | ✓ |
| Hide Speak button when `window.speechSynthesis` is unsupported | | |
| You decide | Standard Web Speech fallback | |

### Q3: Auto-play policy
| Option | Description | Selected |
|--------|-------------|----------|
| Manual Play click only (silent by default) | Consistent with Phase 3 audio policy; never auto-speaks unexpectedly | ✓ |
| Manual Play + optional `'Auto-speak'` toggle | Speaks automatically only if user opts in | |
| You decide | Standard TTS trigger policy | |

---

## Additional Gray Areas Explored

### Privacy Audit Boundary (`privacy.test.ts`)
- **User's choice:** Isolate `fetch()` in `frontend/src/features/interpretClient.ts` only — keep `App.tsx` and all perception/UI files zero-fetch, and add a `privacy.test.ts` rule asserting `interpretClient.ts` never touches `MediaStream`, `<video>`, `<canvas>`, `landmarks`, `toDataURL`, or `toBlob`.

### Few-Shot Prompt & Confidence Thresholds (`LLM-02`)
- **User's choice:** Flag non-user-edited tokens with `confidence < 0.70` as uncertain for the LLM prompt and ambiguity UI (matching Phase 2/3 sensitivity baseline).

### Backend Structure & Dev Runner
- **User's choice:** Add `backend/` package at repo root + add FastAPI/Uvicorn/HTTPX/Pydantic/python-dotenv to `pyproject.toml` + `tests/test_backend_interpret.py` + root dev script, sharing `.venv` and `pytest`.

---

## the agent's Discretion

- Exact Pydantic schema field names beyond the agreed provenance/guardrail fields, rate-limit window defaults, and Tailwind dark-slate styling details.
- Exact few-shot ASL-to-English examples in `backend/prompts.py` and deterministic formatting in `LLM_MOCK_MODE=true`.

## Deferred Ideas

None — discussion stayed strictly within Phase 5 scope (`INT-01`, `INT-02`, `LLM-01`, `LLM-02`, `LLM-03`, `TTS-01`).
