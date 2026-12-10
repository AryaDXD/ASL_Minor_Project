# Phase 5: Intermediate Representation & Guardrailed LLM Interpretation - Context

**Gathered:** 2026-12-11
**Status:** Ready for planning

<domain>
## Phase Boundary

Deliver a structured, versioned intermediate JSON representation (`INT-01`) with a dedicated token stream review & editing panel (`INT-02`), a secure FastAPI backend proxy with a constrained few-shot LLM prompt (`temperature <= 0.2`) and anti-hallucination guardrails (`LLM-01`, `LLM-02`), a side-by-side "AI Interpretation" display (`LLM-03`), and browser Web Speech API text-to-speech playback (`TTS-01`).

All Phase 1–4 architectural contracts remain locked: local on-device MediaPipe + ONNX Runtime Web WASM CPU inference, zero raw webcam frame or landmark streaming (`DEP-03`), and preservation of `bufferText` / `recentGlosses` across camera/mode transitions.

**Out of scope (deferred to later phases):** Formal signer-independent academic evaluation metrics (Macro-F1, confusion matrices, CER/WER, CPU latency benchmarks) and `DATASET_CARD.md` provenance documentation (`Phase 6`).

</domain>

<decisions>
## Implementation Decisions

### Intermediate Representation & Unified Token Stream (INT-01, INT-02)
- **D-01:** Maintain a **unified mixed token stream** combining fingerspelled words and isolated vocabulary glosses into a single ordered sequence for sentence-level interpretation. — **Reversibility:** `costly` — defines the shared `IntermediateRecord` JSON schema (`schema_version`, ordered `tokens[]` with `id`, `type`, `value`, `confidence`, `timestamp`, `source`) across frontend TypeScript and backend Pydantic v2.
- **D-02:** Feed tokens into the unified stream via **explicit `'Add Word'` from `FingerspellingBuffer`** (capturing the spelled word, per-letter confidences if available, and timestamp) and **auto-append of accepted non-Unknown `VocabularyCard` glosses** (with timestamp and confidence).
- **D-03:** Provide **full token stream review controls** in the UI before sending to the LLM: delete individual tokens, inline edit token text, reorder (`Move Left` / `Move Right`), clear all, and a toggleable raw JSON inspector showing the exact `INT-01` payload.
- **D-04:** **Preserve CV provenance on user edits**: editing a token inline sets `edited_by_user: true`, retains `original_value`, and sets effective `confidence = 1.0` for user-confirmed text so downstream prompts and evaluations distinguish raw CV predictions from user corrections.

### FastAPI Backend Proxy & LLM Provider (LLM-01)
- **D-05:** Implement the FastAPI backend as a **`backend/` package at the repository root** (`main.py`, `schemas.py`, `llm_client.py`, `prompts.py`, `rate_limit.py`, `.env.example`), adding `fastapi`, `uvicorn`, `httpx`, `pydantic`, and `python-dotenv` to `pyproject.toml` so it shares `.venv` and `pytest` (`tests/test_backend_interpret.py`). — **Reversibility:** `costly` — defines repo packaging and deployment entry points.
- **D-06:** Build an **OpenAI-compatible async `HTTPX` LLM adapter** configured via server-side environment variables (`LLM_API_BASE`, `LLM_API_KEY`, `LLM_MODEL`), supporting OpenAI, Gemini OpenAI-compatible endpoints, and local Ollama/vLLM without exposing keys to the browser.
- **D-07:** When `LLM_API_KEY` is unconfigured, **return an explicit `503 Service Unavailable`** by default, paired with an **opt-in `LLM_MOCK_MODE=true` environment flag** for offline E2E demos and automated UI tests.
- **D-08:** Route frontend requests through a **Vite `/api` dev proxy** (defaulting to same-origin `/api/v1/interpret` with configurable `VITE_API_BASE_URL`) and enforce strict CORS allowlists on FastAPI.
- **D-09:** Enforce **strict backend security & privacy guardrails**: Pydantic v2 payload bounds (`max_tokens <= 50`, `max_value_length <= 64`, `schema_version` validation), in-memory per-IP rate limiting, 15s outbound `HTTPX` timeout, and **zero-content logging** (log status, latency, and token count only — never user sign text).

### Anti-Hallucination Guardrails & Side-by-Side UI (LLM-02, LLM-03)
- **D-10:** Enforce **`temperature <= 0.2`** and a **constrained few-shot system prompt** (covering ASL topic-comment order, omitted copulas/articles, and fingerspelled proper nouns) returning structured JSON: `interpretation`, `ambiguity_notes`, `clarification_question`, and `low_confidence_tokens`.
- **D-11:** Flag any non-user-edited token with **`confidence < 0.70`** as low-confidence in the intermediate record and prompt so the LLM surfaces uncertainty rather than silently guessing.
- **D-12:** Place the **Token Stream Review & Side-by-Side AI Interpretation** panel as a **full-width section below the two-column camera/recognition row** in `App.tsx`, with Raw Recognized Tokens on the left and AI Interpretation on the right (`LLM-03`).
- **D-13:** Trigger translation only via an **explicit `'Interpret with AI'` button** (never auto-firing on sign commit), and display a **stale-result indicator** (`Outdated — tokens modified`) whenever the token stream is edited after an interpretation was generated.
- **D-14:** Mark the output with a **distinct `'AI Interpretation'` badge, model/mock-mode indicator, brief non-certified-interpreter disclaimer, and a Copy-to-Clipboard button**.

### Web Speech TTS & Privacy Boundary (TTS-01, DEP-03)
- **D-15:** Implement TTS playback using `window.speechSynthesis` with a **Play / Stop toggle, speech rate selector (`0.8x`, `1.0x`, `1.2x`)**, manual Play only (silent by default), disabled button + `"Speech synthesis unavailable in this browser"` hint when unsupported, and automatic `speechSynthesis.cancel()` on unmount or re-interpretation.
- **D-16:** **Isolate all `fetch()` calls strictly inside `frontend/src/features/interpretClient.ts`**, keeping `App.tsx` and all camera/landmark/UI modules zero-fetch in `frontend/src/__tests__/privacy.test.ts` while asserting `interpretClient.ts` never imports or touches `MediaStream`, `<video>`, `<canvas>`, `landmarks`, `toDataURL`, or `toBlob`. — **Reversibility:** `costly` — enforces the `DEP-03` privacy test contract.

### the agent's Discretion
- Exact Pydantic schema field names beyond the agreed provenance/guardrail fields, exact rate-limit window defaults (e.g., 20 req/min), and exact Tailwind styling consistent with the existing dark slate UI tokens.
- Exact few-shot examples in `backend/prompts.py` and deterministic formatting in `LLM_MOCK_MODE=true`.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project Scope & Phase 5 Requirements
- `.planning/ROADMAP.md` — Phase 5 Goal, dependencies, and success criteria (`INT-01`, `INT-02`, `LLM-01`, `LLM-02`, `LLM-03`, `TTS-01`)
- `.planning/REQUIREMENTS.md` — Requirement definitions for `INT-01`, `INT-02`, `LLM-01`, `LLM-02`, `LLM-03`, `TTS-01`, `DEP-03`
- `project.md` §9 — Intermediate representation rationale, LLM responsibilities/constraints, and backend security rules

### Locked Perception & Privacy Contracts
- `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-CONTEXT.md` — Zero-streaming privacy boundary (`DEP-03`)
- `.planning/phases/03-stateful-fingerspelling-buffer-dynamic-letter-recognition/03-CONTEXT.md` — Silent-by-default audio policy (`D-08`) and buffer preservation (`D-09`)
- `.planning/phases/04-isolated-vocabulary-recognition/04-CONTEXT.md` — `recentGlosses` handoff and `ModeSwitcher` workspace structure

### Existing Implementation Entry Points
- `frontend/src/App.tsx` — Two-column dashboard layout, `bufferText` & `recentGlosses` state
- `frontend/src/hooks/useFingerspellingBuffer.ts` — Fingerspelling buffer state and commit lifecycle
- `frontend/src/components/FingerspellingBuffer.tsx` — Fingerspelling text buffer UI where `'Add Word'` connects
- `frontend/src/components/VocabularyCard.tsx` — Accepted WLASL100 gloss source
- `frontend/src/types/inference.ts` — `VocabClassificationResult`, `ClassificationResult`, `DEFAULT_SENSITIVITY_THRESHOLD` (`0.70`)
- `frontend/src/__tests__/privacy.test.ts` — Zero-streaming static & runtime privacy audit
- `pyproject.toml` — Python project dependencies and pytest configuration

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `frontend/src/hooks/useFingerspellingBuffer.ts` & `frontend/src/components/FingerspellingBuffer.tsx`: Already manage committed fingerspelling text; adding an `'Add Word'` action pushes the finalized word into the unified token stream without disrupting letter-by-letter editing.
- `frontend/src/App.tsx`: Already tracks `vocabResult` acceptance (`!vocabResult.isUnknown && vocabResult.predictedGloss`) and can emit full token objects (`gloss`, `confidence`, `timestamp`) directly into the unified token stream.
- `frontend/src/types/inference.ts`: Defines `DEFAULT_SENSITIVITY_THRESHOLD = 0.70`, matching the Phase 5 low-confidence flag threshold (`D-11`).

### Established Patterns
- All frontend modules are audited by `frontend/src/__tests__/privacy.test.ts`; isolating `fetch()` inside `interpretClient.ts` preserves the zero-fetch invariant across `App.tsx` and all perception/UI files.
- Audio features are silent by default (Phase 3 `CommitAudioCue`), which carries directly into manual-only Web Speech TTS playback (`D-15`).

### Integration Points
- `frontend/vite.config.ts`: Add `/api` proxy targeting `http://127.0.0.1:8000` for local FastAPI development (`D-08`).
- `frontend/src/App.tsx`: Manage unified `tokenStream` state, wire `'Add Word'` from `FingerspellingBuffer` and accepted `vocabResult` from `VocabularyCard`, and render the full-width `TokenStreamPanel` + `InterpretationPanel` below the main grid.
- `pyproject.toml`: Add `fastapi`, `uvicorn`, `httpx`, `pydantic`, `python-dotenv` for `backend/` and `tests/test_backend_interpret.py`.

</code_context>

<specifics>
## Specific Ideas

- **Academic honesty & provenance:** Keeping `edited_by_user` and `original_value` on edited tokens (`D-04`) plus structured `ambiguity_notes` / `low_confidence_tokens` (`D-10`) cleanly separates CV recognition performance from LLM post-processing for Phase 6 evaluation.
- **Offline demo resilience:** `LLM_MOCK_MODE=true` (`D-07`) ensures the full pipeline (tokens -> FastAPI -> structured interpretation -> TTS) can be demonstrated and tested in CI or air-gapped environments without live API keys, while defaulting to an honest `503` when unconfigured.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed strictly within Phase 5 scope (`INT-01`, `INT-02`, `LLM-01`, `LLM-02`, `LLM-03`, `TTS-01`). Formal academic evaluation metrics and `DATASET_CARD.md` remain in Phase 6.

</deferred>

---

*Phase: 05-intermediate-representation-guardrailed-llm-interpretation*
*Context gathered: 2026-12-11*
