# Phase 1: Camera Ingestion, Landmark Perception & Normalization Pipeline - Context

**Gathered:** 2026-11-24  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 1 delivers the foundational browser-based camera capture and hand landmark perception pipeline, privacy-enforced local frame lifecycle, and deterministic landmark normalization with an automated cross-language mathematical parity test rig. This covers browser webcam permissions and device selection, live mirrored preview, client-side MediaPipe Tasks Vision JS 21 3D hand tracking with a toggleable debug skeleton overlay, and deterministic normalization (wrist at origin, rigid palm bone scaling) verified identical between Python and TypeScript.

</domain>

<decisions>
## Implementation Decisions

### Normalization Schema & Feature Layout
- **D-01:** Interleaved coordinate flattening: `[x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]` (63 floats per hand) rather than planar grouping — **Reversibility:** costly — Defines the tensor shape across all model input layers, feature datasets, and parity fixtures.
- **D-02:** Fixed Left-Right slot ordering: Slot 0 = Left hand, Slot 1 = Right hand. Each slot contains 63 landmark coordinates + 1 binary presence flag = 64 floats per hand (total 128 floats per frame) — **Reversibility:** costly — Establishes the multi-hand feature vector layout for static alphabet and temporal isolated models.
- **D-03:** Missing hand representation: Zero-filled coordinates with an explicit binary presence flag (`0.0` absent, `1.0` present) appended to each hand slot — **Reversibility:** costly — Prevents ungrounded coordinate hallucinations while providing clear masking to neural layers.
- **D-04:** Rigid Anatomical Palm Distance: Euclidean distance between Landmark 0 (Wrist) and Landmark 9 (Middle Finger MCP) is used as the normalization denominator ($d_{palm} = \|P_9 - P_0\|$) — **Reversibility:** one-way — Prevents fist/open-hand scale distortion across all model checkpoints and datasets.

### Parity Testing Rig Design
- **D-05:** Golden test vectors stored as standalone JSON at `tests/fixtures/normalization_golden.json`, containing synthetic and sample landmark inputs with expected float32 normalized outputs, consumed identically by Pytest and Vitest — **Reversibility:** reversible — Clean cross-language test pattern.
- **D-06:** Strict numerical tolerance threshold of `1e-5` float32 absolute difference between Python and TypeScript normalization pipelines — **Reversibility:** reversible — Guarantees mathematical identity while accommodating cross-platform float variations.
- **D-07:** Comprehensive test vector coverage including single-hand (left-only and right-only), two-hand, zero-hand (absent), extreme clenching (fists), and scale extremes — **Reversibility:** reversible.
- **D-08:** Unified script command (`npm run test:parity`) that runs Python pytest reference verification and Vitest TypeScript parity tests in sequence — **Reversibility:** reversible.

### the agent's Discretion
- UI layout styling for camera container and control placement (floating toolbar or docked control bar).
- Joint radius and bone line thickness for MediaPipe debug skeleton canvas rendering.
- Exact framing guide boundary dimensions and threshold for "hand out of frame" visual badge alerts.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Architecture & System Contracts
- `.planning/research/ARCHITECTURE.md` §2.1–§2.3 — Perception-inference Web Worker pipeline, normalization math, and parity test rig specifications.
- `.planning/research/STACK.md` §1 & §4 — MediaPipe Tasks Vision JS package details, React/Vite/TypeScript setup, and PyTorch export standards.
- `.planning/research/PITFALLS.md` §1.2–§1.4 — Critical pitfalls regarding orientation stripping, bounding-box distortion, and Python vs JS parity discrepancies.
- `project.md` §6.1–§6.2 — Formal hand representation and normalization requirements.

### Requirements & Roadmap
- `.planning/REQUIREMENTS.md` §Camera & Video Ingestion (`CAM-01`, `CAM-02`, `CAM-03`)
- `.planning/REQUIREMENTS.md` §Hand Landmark Perception & Normalization (`LND-01`, `LND-02`, `LND-03`, `LND-04`)
- `.planning/REQUIREMENTS.md` §Browser CPU Deployment (`DEP-03` - zero video streaming)
- `.planning/ROADMAP.md` §Phase 1 — Phase goal, mode (mvp), and success criteria.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- Fresh repository workspace initialized with Git, `.python-version` (3.11), and `.venv`.
- Modern npm tooling (Vite 6, React 18/19, TypeScript 5.7, Vitest) and Python ML environment (PyTorch 2.5+, MediaPipe 0.10.14+, Pytest) will be configured in Phase 1.

### Established Patterns
- Privacy boundary: Web video frames stay strictly inside local client browser memory; no frames streamed across network or sent to remote backends (`DEP-03`).
- Deterministic feature normalization: Identical mathematical implementation in Python (`src/asl/features/normalization.py`) and TypeScript (`frontend/src/features/normalization.ts`).

### Integration Points
- Frontend webcam component feeding MediaPipe Tasks Vision JS `HandLandmarker`.
- MediaPipe detection output converting into the 128-float normalized tensor fed into future Phase 2 ONNX Runtime Web WASM models.
- Parity test runner validating parity before any model training or offline dataset extraction.

</code_context>

<specifics>
## Specific Ideas

- The live camera feed must be horizontally mirrored (`transform: scaleX(-1)`) so signers experience natural self-monitoring.
- Toggle button for skeleton overlay to allow inspection of landmark tracking quality during development and debugging.
- Non-blocking visual badges for status (e.g. "Hands detected: Left + Right", "Low contrast / lighting warning", "Hand partially out of frame").

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed strictly within Phase 1 scope.

</deferred>

---

*Phase: 1-Camera Ingestion, Landmark Perception & Normalization Pipeline*  
*Context gathered: 2026-11-24*  
