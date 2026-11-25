# Phase 3: Stateful Fingerspelling Buffer & Dynamic Letter Recognition - Context

**Gathered:** 2026-11-25
**Status:** Ready for planning

<domain>
## Phase Boundary

Deliver fluent real-time ASL fingerspelling into an editable text buffer with pre-commit candidate preview (`BUF-01`, `BUF-02`, `BUF-03`) and temporal movement-defined letter recognition for **J** and **Z** (`ALP-02`), alongside camera-stop Standby reset and priority functional/layout fixes carried forward from the Phase 2 UI audit (`02-UI-REVIEW.md`).

All Phase 1 and Phase 2 architectural constraints remain locked: 128-float Slot 0 Left / Slot 1 Right interleaved normalization vector, local on-device WASM CPU execution in Web Workers, and zero raw webcam streaming.

**Out of scope (deferred to later phases):** Isolated whole-word WLASL100 vocabulary recognition (`Phase 4`), structured intermediate JSON + FastAPI LLM gloss-to-English interpretation + Web Speech TTS (`Phase 5`), and formal academic evaluation / `DATASET_CARD.md` documentation (`Phase 6`).

</domain>

<decisions>
## Implementation Decisions

### Dynamic J & Z Recognition & Data Strategy (ALP-02)
- **D-01:** Acquire dynamic J and Z trajectory sequences via a **guided webcam landmark clip recorder paired with synthetic speed, scale, and mirror augmentation** (grounded finding: `dataset/ASL_Alphabet_Dataset/asl_alphabet_train/` contains only static J and Z images, with zero video or landmark trajectory clips). — **Reversibility:** `costly` — changing sequence acquisition format alters offline feature extraction, signer-independent split manifests, and temporal training pipelines.
- **D-02:** Ship the **guided webcam capture utility alongside a synthetic J/Z and static-negative trajectory bootstrap first** so end-to-end training, ONNX export, worker execution, and automated tests pass immediately offline, while supporting seamless fine-tuning on developer-recorded webcam clips at a human checkpoint.
- **D-03:** Arbitrate between static letters and dynamic gestures using a **parallel rolling-window temporal classifier** that outputs `J`, `Z`, or `Non-Dynamic` alongside the Phase 2 25-class static MLP (`alphabet_mlp.onnx`), overriding static predictions (such as `'I'` or `'D'`) whenever dynamic trajectory confidence clears its gate. — **Reversibility:** `costly` — defines dual static/dynamic inference orchestration inside `frontend/src/workers/inference.worker.ts` and `frontend/src/types/inference.ts`.
- **D-04:** **Register `J` or `Z` immediately** when the completed temporal stroke clears the classifier gate (without requiring an extra static endpoint hold), and briefly **suppress adjacent static `'I'` / `'D'` frames during refractory cooldown** so stroke entry/exit poses do not cause duplicate insertions.

### Stateful Sequence Decoder & Candidate Preview (BUF-01, BUF-02)
- **D-05:** Use a **Balanced hold cadence (~350–400ms steady pose combined with rolling majority voting)** as the default letter commit timing, paired with an optional **speed preset selector** so users can tune responsiveness without sacrificing anti-flooding protection.
- **D-06:** Enforce strict **non-flooding consecutive repeat rules** for double letters (`"LL"`, `"OO"`): continuously holding a static sign never auto-repeats; emitting a consecutive identical letter requires either **briefly releasing through `IDLE` / `"nothing"` / transition OR performing a subtle lateral slide/bounce motion after the refractory cooldown**.
- **D-07:** Display real-time **candidate preview (`BUF-02`)** in two synchronized views: a **hold-progress indicator inside `LiveAlphabetCard`** tracking dwell progress toward locking, and a **muted ghost character preview at the active buffer cursor** immediately prior to commit.
- **D-08:** Confirm each committed character with a **brief visual highlight pulse** on commit; keep commit confirmation **silent by default with an optional subtle sound/click toggle**.

### Phase 2 Carry-Forward Polish & Standby Behavior
- **D-09:** When toggling the camera **OFF**, **reset all live recognition state back to Standby** (`confidence`, `runnerUps`, `latencyMs`, active candidate dwell progress, and the rolling J/Z trajectory buffer) **while preserving the accumulated fingerspelled text buffer intact**.
- **D-10:** Bundle Phase 2 UI audit (`02-UI-REVIEW.md`) **priority functional, layout, and jargon-removal fixes** into Phase 3 frontend work:
  - Reset `useAlphabetClassifier` state cleanly when `enabled` becomes `false` and guard `LiveAlphabetCard` standby rendering from stale confidence/runner-up leaks.
  - Surface `useHandLandmarker().error` in `App.tsx` instead of remaining stuck on `"Loading Model..."`.
  - Wrap the application with a React `ErrorBoundary`.
  - Keep the confidence bar track mounted inside `LiveAlphabetCard` to eliminate the 22px layout shift on hand entry/exit.
  - Add responsive wrapping (`flex-wrap`) to headers and toolbars for mobile/tablet viewports, replace invalid `bg-slate-850/80` with a valid Tailwind slate class, and strip internal phase/requirement tags (`"Phase 02:"`, `"LND-02"`) from user-facing headers.

### Fingerspelling Text Buffer Defaults (BUF-03 — Agent Discretion)
*(User opted to defer detailed UX choices on the optional Text Buffer layout/shortcuts area to planning/implementation defaults anchored to `BUF-03`.)*
- Place the editable fingerspelling buffer prominently in the right workspace column paired with `LiveAlphabetCard`.
- Expose explicit **SPACE, BACKSPACE, CLEAR, and PAUSE** UI controls plus matching physical keyboard shortcuts that stay inactive while a text input/textarea holds keyboard focus.
- **`PAUSE`** freezes appending newly decoded characters to the text buffer while keeping webcam preview, hand landmarks, and live candidate recognition visible.

### the agent's Discretion
- Temporal model architecture (`1D-CNN` vs compact `GRU`), rolling window length (`T`), derived temporal motion features (displacement deltas, fingertip velocities), and mirrored left/right trajectory augmentation details for `J` and `Z`, provided `ALP-02` isolation from static `I`/`D` holds and CPU WASM latency budget (`< 10ms`) are preserved.
- Exact visual placement/styling of the editable buffer, speed preset steps, optional audio cue synthesis (e.g., lightweight Web Audio click), keyboard shortcut keys (`Space`, `Backspace`, `Escape`/`Delete`, `P`), and lateral slide/bounce displacement threshold for double letters.
- Additional cosmetic cleanup from `02-UI-REVIEW.md` beyond `D-10` (such as strict 4-size typography normalization or slider active-track CSS) only where convenient while modifying touched components.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project Scope & Phase 3 Requirements
- `.planning/ROADMAP.md` — Phase 3 Goal, dependencies, and success criteria
- `.planning/REQUIREMENTS.md` — Requirement definitions for `ALP-02`, `BUF-01`, `BUF-02`, `BUF-03`
- `project.md` §7.2, §8 — Dynamic letter isolation rationale (`J`/`Z` vs static poses) and stateful fingerspelling decoder design rules

### Locked Perception & Static Inference Contracts
- `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-CONTEXT.md` — Locked 128-float Slot 0 Left / Slot 1 Right interleaved landmark normalization tensor and cross-language `1e-5` parity contract
- `.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-CONTEXT.md` — Locked 25-class static MLP contract, `mirror_normalized_tensor`, default 0.70 threshold (`0.50–0.90`), zero-presence bypass, and CPU WASM Web Worker pipeline
- `.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UI-REVIEW.md` — Phase 2 UI audit findings defining the carry-forward functional and layout fixes in `D-10`

### Research & Failure Modes
- `.planning/research/FEATURES.md` — Fingerspelling decoder, candidate preview, and `J`/`Z` feature benchmarks
- `.planning/research/PITFALLS.md` — Pitfalls 5 & 6: frame-flooding, epenthetic transition noise, double-letter lateral motion, and treating dynamic `J`/`Z` as static frames

### Existing Implementation Entry Points
- `frontend/src/types/inference.ts` — `ClassificationResult`, `WorkerInMessage`, `WorkerOutMessage`, sensitivity threshold constants
- `frontend/src/workers/inference.worker.ts` — ONNX Runtime Web WASM worker loop (`INIT`, `SET_THRESHOLD`, `CLASSIFY`, `isZeroPresence`, `softmax`, `rankCandidates`)
- `frontend/src/hooks/useAlphabetClassifier.ts` — `AlphabetClassifierController` (drop-frame backpressure + zero-presence bypass) and React lifecycle hook
- `frontend/src/hooks/useHandLandmarker.ts` — MediaPipe `HandLandmarker` hook exposing `error` and normalized `HandDetection[]`
- `frontend/src/components/LiveAlphabetCard.tsx` — Live prediction display card, confidence bar, top-3 runner-ups, and `LatencyBadge`
- `frontend/src/App.tsx` — Two-column dashboard layout (`lg:col-span-7` webcam left, `lg:col-span-5` right sidebar)
- `frontend/public/models/alphabet_classes.json` — Deployed 25 static labels (`A`–`I`, `K`–`Y`, `nothing`)

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `frontend/src/workers/inference.worker.ts`: Already loads `.onnx` models via `onnxruntime-web` (`wasm` EP), enforces threshold gating, computes `softmax`, and ranks top candidates — naturally extendable for rolling trajectory buffering and dual static/dynamic arbitration.
- `frontend/src/hooks/useAlphabetClassifier.ts`: `AlphabetClassifierController` provides pure TypeScript worker orchestration cleanly decoupled from React DOM for fast Vitest unit tests.
- `frontend/src/components/LiveAlphabetCard.tsx`: Provides dark slate card structure, semantic emerald/cyan/amber confidence theming, and stable 3-slot runner-up placeholders.

### Established Patterns
- Per-frame features follow the locked 128-float `[Left (63 + flag), Right (63 + flag)]` tensor layout; static training leveraged `mirror_normalized_tensor` so single-hand left and right signers share symmetric normalization.
- `frontend/public/models/alphabet_classes.json` contains `A`–`I`, `K`–`Y`, and `"nothing"` (25 classes) — meaning `"nothing"` already exists as an explicit non-sign signal, while `SPACE` and `DELETE`/`BACKSPACE` belong strictly to `BUF-03` UI/keyboard buffer controls.
- Web Workers own ONNX WASM inference using a single-slot non-blocking drop policy so CPU inference never queues stale frames or blocks the React main thread.

### Integration Points
- `frontend/src/types/inference.ts` & `frontend/src/workers/inference.worker.ts`: Extend worker payloads/results cleanly with dynamic trajectory state and reset messages without breaking existing Phase 2 telemetry.
- `frontend/src/hooks/useAlphabetClassifier.ts`: Clear stale `result` state back to `INITIAL_IDLE_RESULT` when `enabled` switches to `false` (`D-09`, `D-10`).
- `frontend/src/App.tsx`: Mount the stateful sequence decoder and Fingerspelling Text Buffer in the `lg:col-span-5` right column, wire `useHandLandmarker().error` to `StatusAlerts`, wrap root render with `ErrorBoundary`, and clean up header/toolbar wrapping & labels (`D-10`).

</code_context>

<specifics>
## Specific Ideas

- **Dataset reality check:** Existing `dataset/ASL_Alphabet_Dataset/asl_alphabet_train/J` and `Z` folders contain static still images only — Phase 3 explicitly introduces a guided webcam trajectory capture utility paired with synthetic bootstrap & speed/scale/mirror augmentation (`D-01`, `D-02`).
- **Stroke completion UX:** Tracing `J` or `Z` commits right when the temporal stroke concludes and temporarily suppresses static `'I'` / `'D'` predictions during cooldown (`D-04`), avoiding the need to freeze at the end of a dynamic letter.
- **Zero auto-repeat on static hold:** Double letters like `"LL"` require either a release gap or a gentle lateral slide/bounce after cooldown (`D-06`), preventing held poses from flooding duplicate characters.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed strictly within Phase 3 scope (`ALP-02`, `BUF-01`, `BUF-02`, `BUF-03`, plus Phase 2 carry-forward polish). Isolated whole-word vocabulary (`WLASL100`), LLM gloss-to-English backend proxy + TTS, and academic metric evaluation remain scoped to Phases 4, 5, and 6 respectively.

</deferred>

---

*Phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition*
*Context gathered: 2026-11-25*
