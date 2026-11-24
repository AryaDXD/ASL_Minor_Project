# Phase 2: Static Alphabet Modeling & CPU Browser Inference - Context

**Gathered:** 2026-11-25  
**Status:** Ready for planning  

<domain>
## Phase Boundary

Phase 2 delivers a lightweight neural network (PyTorch MLP) trained on the 128-float normalized landmark representation for the 24 static ASL alphabet letters (A–Y excluding dynamic J and Z) plus an Idle/Background class (25 classes total). The trained model is exported to ONNX Opset 17, verified with numerical parity checks against PyTorch outputs, and deployed client-side in the browser using `onnxruntime-web` (WebAssembly with SIMD) inside a dedicated non-blocking Web Worker. The frontend renders real-time predicted letter classifications, confidence metrics, top-3 candidate runner-ups, dynamic threshold controls, and CPU latency telemetry alongside the live mirrored webcam feed.

</domain>

<decisions>
## Implementation Decisions

### Training Data & Dataset Strategy
- **D-01:** Target classes: 24 static letters (A–Y excluding motion letters J & Z) plus the `nothing` class mapped to Idle/Background (25 classes total). Dynamic motion letters J and Z are explicitly deferred to Phase 3 temporal trajectory modeling — **Reversibility:** costly — Defines classification layer output dimension (25 units) across training, ONNX export, and client decoding.
- **D-02:** Landmark Extraction Volume: Agent discretion to optimize sample size during extraction script benchmarking based on class landmark detection rates (targeting ~1,000–3,000 high-confidence samples per class with stratified train/validation/test splits) — **Reversibility:** reversible — Extraction script generates versioned landmark dataset in `data/features/`.
- **D-03:** Symmetric Hand Invariance Augmentation: Automatically mirror normalized landmarks during dataset preparation and training so the model recognizes fingerspelling from either Left hand (Slot 0) or Right hand (Slot 1) without hand preference restriction — **Reversibility:** costly — Prevents handedness bias in model weights.

### Idle & Ambiguity Handling
- **D-04:** Dynamic Confidence Thresholding: Default threshold of 0.70 with a user-facing sensitivity slider (range 0.50 to 0.90) in the UI. Predictions below the threshold or predicting the `nothing` class are categorized as Idle / Uncertain — **Reversibility:** reversible — Provides flexible adaptation to variable webcam clarity while fulfilling ALP-03.
- **D-05:** Zero-Presence Hardware Bypass: When hand presence flags at indices 63 and 127 are both 0.0 (no hands visible in webcam), skip ONNX inference entirely and emit Idle state immediately — **Reversibility:** reversible — Eliminates unnecessary CPU cycles and power consumption.

### Prediction UI & Visual Feedback
- **D-06:** Prominent Letter Card + Top-3 Runner-ups: Render a large predicted letter card (font size 4xl/5xl) with a color-coded confidence progress bar (emerald $\ge 0.85$, cyan $0.70-0.84$, amber $< 0.70$) and top-3 candidate runner-up probabilities (e.g. `A: 92%`, `S: 5%`, `E: 2%`) — **Reversibility:** reversible — Offers clear visual feedback for signers adjusting handshape nuances.
- **D-07:** Dashboard Layout Placement: Position the Live Letter Recognition Card prominently at the top of the right column, with the technical Normalization Inspector collapsible underneath it — **Reversibility:** reversible — Keeps primary signing feedback at eye level adjacent to the video feed.

### Inference Worker & Performance Telemetry
- **D-08:** Non-blocking Drop-frame Strategy: The Web Worker processes the latest available normalized tensor; if the worker is still computing when a new camera frame arrives, intermediate frames are dropped to guarantee zero latency buildup and sub-10ms UI responsiveness — **Reversibility:** reversible.
- **D-09:** Live CPU Telemetry Badge: Render a real-time CPU latency badge (e.g., `Inference: 3.2ms • 30 FPS • CPU WASM`) in the UI header / card to provide empirical proof of academic sub-10ms CPU inference requirements — **Reversibility:** reversible.

### the agent's Discretion
- Exact MLP hidden layer dimensions (e.g., [256, 128] vs [128, 64]) with ReLU/GELU and Dropout (0.2) based on validation accuracy and ONNX WASM execution speed.
- Multiprocessing batch size and worker count in `extract_landmarks.py`.
- Exact UI slider styling and tooltip explanations for sensitivity adjustment.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Architecture & System Contracts
- `.planning/research/ARCHITECTURE.md` §2.1–§2.3 — Web Worker architecture, ONNX Runtime Web WASM integration, and 128-float input tensor format.
- `.planning/research/STACK.md` §1 — PyTorch 2.5+, ONNX Opset 17 export rules, and `onnxruntime-web` WASM configuration.
- `.planning/research/PITFALLS.md` §1.1 & §1.4 — Main thread inference blocking, Web Worker asset path resolution, and class imbalance pitfalls.
- `project.md` §5.1, §6.1, §7.1 — Dataset strategy, feature normalization contract, and static alphabet classifier requirements.

### Phase 1 Precedents & Existing Implementations
- `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-CONTEXT.md` — Decisions D-01 through D-04 (128-float layout, rigid palm scaling, presence flags).
- `src/asl/features/normalization.py` — Python deterministic normalization implementation.
- `frontend/src/features/normalization.ts` — TypeScript deterministic normalization implementation.
- `tests/fixtures/normalization_golden.json` — Parity test vectors.

### Requirements & Roadmap
- `.planning/REQUIREMENTS.md` §Alphabet & Dynamic Letter Recognition (`ALP-01`, `ALP-03`)
- `.planning/REQUIREMENTS.md` §Browser CPU Deployment (`DEP-01`, `DEP-02`)
- `.planning/ROADMAP.md` §Phase 2 — Phase goal, mode (mvp), and success criteria.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `frontend/src/features/normalization.ts`: `normalizeFrame(handDetections)` returns `Float32Array(128)` ready to be passed directly to the Web Worker via `postMessage`.
- `frontend/src/hooks/useHandLandmarker.ts`: Provides continuous detection stream with `requestVideoFrameCallback`.
- `frontend/src/components/CameraFeed.tsx` and `frontend/src/components/SkeletonOverlay.tsx`: Provide verified mirrored video feed with 21-joint skeleton tracking.
- `dataset/ASL_Alphabet_Dataset`: Local image dataset containing 29 classes ready for offline landmark feature extraction.

### Established Patterns
- Strict float parity between Python reference implementations and TypeScript browser code.
- Zero raw video streaming: all perception and ONNX neural evaluations execute strictly client-side on consumer CPU hardware.
- High-contrast accessible color palette (slate-950 background, emerald green for right hand / confident, cyan for left hand / runner-ups, amber for alerts / uncertain).

### Integration Points
- Python training pipeline: `scripts/extract_landmarks.py` -> `scripts/train_alphabet.py` -> `scripts/export_onnx.py` producing `frontend/public/models/alphabet_mlp.onnx`.
- Frontend inference worker: `frontend/src/workers/inference.worker.ts` importing `onnxruntime-web` and evaluating `alphabet_mlp.onnx`.
- React integration hook: `useAlphabetClassifier(normalizedTensor, options)` coordinating worker communication and returning `{ predictedLabel, confidence, runnerUps, isIdle, latencyMs, fps }`.
- UI view: `LiveAlphabetCard` added to `frontend/src/App.tsx` in the right column above `NormalizationInspector`.

</code_context>

<specifics>
## Specific Ideas

- The live letter card should show a clear state transition: displaying the large letter when confident ($\ge 0.70$), shifting to an "Uncertain" indicator when transitioning between handshapes ($< 0.70$), and displaying "Idle" when hands are down.
- Runner-up probabilities (top 3) give signers visual feedback on confusions (such as M vs N or A vs S), improving user confidence and explainability.
- Sensitivity slider allows users on lower-grade webcams or under dim lighting to tune recognition responsiveness.

</specifics>

<deferred>
## Deferred Ideas

- **Dynamic letters J and Z:** Motion stroke trajectory modeling is deferred to Phase 3 (`ALP-02`).
- **Debounced sentence typing / word buffer:** Majority voting text accumulation is deferred to Phase 3 (`BUF-01`, `BUF-02`, `BUF-03`).
- **Whole-word sign recognition:** WLASL100 isolated sign vocabulary is deferred to Phase 4 (`SGN-01`–`SGN-03`).

</deferred>

---

*Phase: 2-Static Alphabet Modeling & CPU Browser Inference*  
*Context gathered: 2026-11-25*
