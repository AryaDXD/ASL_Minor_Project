# Phase 4: Isolated Vocabulary Recognition - Context

**Gathered:** 2026-12-10
**Status:** Ready for planning

<domain>
## Phase Boundary

Deliver bounded-clip whole-word ASL recognition over the **WLASL100** core vocabulary (`SGN-01`), explicit **Push-to-Sign** recording boundary controls (`SGN-02`), and explicit **Unknown/Other** rejection for out-of-vocabulary or low-confidence gestures (`SGN-03`).

All Phase 1–3 architectural contracts remain locked: 128-float Slot 0 Left / Slot 1 Right interleaved normalization vector, 8-float hand anchors, 140-float per-frame trajectory tensor with `< 1e-5` Python/TypeScript parity, local on-device ONNX Runtime Web WASM CPU execution in `inference.worker.ts`, and zero raw webcam streaming (`privacy.test.ts`).

**Out of scope (deferred to later phases):** Structured intermediate JSON + FastAPI LLM gloss-to-English interpretation + Web Speech TTS (`Phase 5`), and formal signer-independent evaluation benchmarks / `DATASET_CARD.md` (`Phase 6`).

</domain>

<decisions>
## Implementation Decisions

### WLASL100 Dataset Acquisition & Bootstrap (SGN-01, SGN-03)
- **D-01:** Build standard `dataset/WLASL100/` ingestion (`WLASL_v0.3.json` + `videos/*.mp4`) paired with a **`--bootstrap-synthetic` smoke-test mode** (mirroring Phase 3's `prepare_dynamic_data.py` pattern) so offline training, ONNX Opset 17 export, WASM worker inference, and automated parity/UI tests run end-to-end immediately before full WLASL100 videos are placed on disk. — **Reversibility:** `costly` — defines the offline data pipeline CLI contract and `wlasl100_classifier.onnx` artifact layout.
- **D-02:** Train a **100-class closed-set WLASL100 temporal classifier** (`WlaslBiGRU` over fixed `T = 32` resampled `140`-float trajectory clips) and implement **`Unknown/Other` rejection (`SGN-03`) via post-hoc Maximum Softmax Probability (MSP) + Normalized Shannon Entropy gating** calibrated on held-out non-WLASL/resting motions rather than training a 101st catch-all class. — **Reversibility:** `costly` — defines `wlasl100_classifier.onnx` output head `(B, 100)` and worker/gating contract.

### Mode Switching & Workspace Layout (SGN-02)
- **D-03:** Add an explicit **Mode Switcher (`Fingerspelling` | `Vocabulary`)** as a segmented toggle in the right workspace/header. `Fingerspelling` remains the default on page load and retains `Spacebar` → `INSERT_SPACE` (`bufferControls.ts`); `Vocabulary` binds `Spacebar` to Push-to-Sign and swaps in the Vocabulary controls and gloss result card. — **Reversibility:** `costly` — structures `App.tsx` workspace state and keyboard shortcut ownership.
- **D-04:** **Preserve the accumulated Fingerspelling text buffer intact across mode switches** (consistent with Phase 3 camera-stop preservation `D-09`), pausing/hiding the fingerspelling buffer while in `Vocabulary` mode and cleanly canceling any active Push-to-Sign recording if switching back to `Fingerspelling` or stopping the camera.

### Push-to-Sign Recording & Unknown Rejection UX (SGN-02, SGN-03)
- **D-05:** Implement Push-to-Sign as **Hold-to-Sign** via Spacebar hold or pointer press-and-hold on the UI button: holding records normalized landmark frames `(N, 128)` + anchors `(N, 8)`, releasing triggers resampling & classification immediately, a **4-second (`MAX_CLIP_FRAMES = 120`) auto-stop cap** prevents unbounded memory growth, and clips shorter than **~0.2s (`MIN_CLIP_FRAMES = 6`)** or lacking valid hand frames are rejected without forcing a prediction.
- **D-06:** Surface out-of-vocabulary or low-confidence rejections with a **distinct `Unknown / Other` badge and human-readable reason** (e.g., low confidence, high ambiguity, insufficient hand frames, or clip too short), paired with a **user-tunable Vocabulary confidence sensitivity slider** (reusing the `SensitivitySlider` pattern from `LiveAlphabetCard`).

### Gloss Result & Candidate Display (SGN-01)
- **D-07:** Display the Vocabulary result card with the **top predicted gloss, confidence bar, inference latency badge, Top-3 candidate runner-ups, and a compact recent recognized glosses chip list (with Clear)** so users can inspect alternatives and prepare a clean gloss sequence ahead of Phase 5's intermediate representation.

### the agent's Discretion
- Exact `WlaslBiGRU` hidden dimensions, dropout, label smoothing, and default calibrated MSP/entropy gate thresholds (`0.55` / `0.55` starting baseline in `04-RESEARCH.md`), provided WASM CPU inference remains fast (`< 15ms` per clip) and `onnxruntime` CPU parity stays `< 1e-5`.
- Exact visual layout, Tailwind styling, and ARIA live-region details for `ModeSwitcher`, `PushToSignButton`, and `VocabularyCard` consistent with the existing dark slate UI tokens.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project Scope & Phase 4 Requirements
- `.planning/ROADMAP.md` — Phase 4 Goal, dependencies, and success criteria (`SGN-01`, `SGN-02`, `SGN-03`)
- `.planning/REQUIREMENTS.md` — Requirement definitions for `SGN-01`, `SGN-02`, `SGN-03`, `DEP-01`, `DEP-03`
- `.planning/phases/04-isolated-vocabulary-recognition/04-RESEARCH.md` — Verified `T = 32` resampling, `WlaslBiGRU` architecture, OOD MSP+Entropy gating, and Wave 0 test plan

### Locked Perception & Worker Contracts
- `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-CONTEXT.md` — Locked 128-float Slot 0 Left / Slot 1 Right normalization tensor and `1e-5` parity contract
- `.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-CONTEXT.md` — Locked `mirror_normalized_tensor`, WASM SIMD Web Worker pattern, and `SensitivitySlider` UX
- `.planning/phases/03-stateful-fingerspelling-buffer-dynamic-letter-recognition/03-CONTEXT.md` — Locked 140-float trajectory tensor, `DynamicJZGRU` ONNX Opset 17 export pattern, and camera-stop state reset (`D-09`)

### Existing Implementation Entry Points
- `src/asl/features/trajectory.py` & `frontend/src/features/trajectory.ts` — Existing 140-float trajectory feature builders
- `src/asl/models/dynamic_jz.py` — Existing compact GRU + ONNX Opset 17 pattern
- `frontend/src/features/bufferControls.ts` — Existing Fingerspelling `Space` shortcut & input-focus guard
- `frontend/src/workers/inference.worker.ts` — Existing ONNX Runtime Web WASM worker loop
- `frontend/src/App.tsx` — Existing two-column dashboard layout (`lg:col-span-7` camera, `lg:col-span-5` workspace)
- `frontend/src/__tests__/privacy.test.ts` — Zero-streaming static & runtime privacy audit

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `src/asl/features/trajectory.py` & `frontend/src/features/trajectory.ts`: Already compute the 140-float per-frame trajectory vector from `(N, 128)` frames and `(N, 8)` anchors — Phase 4 only needs deterministic `T = 32` uniform clip resampling before feeding this pipeline.
- `frontend/src/workers/inference.worker.ts`: Already manages `onnxruntime-web` WASM sessions, `softmax`, and candidate ranking — extendable with `INIT_VOCAB` and `CLASSIFY_CLIP` without spawning a second worker.
- `frontend/src/components/SensitivitySlider.tsx` & `LatencyBadge.tsx`: Ready-to-reuse UI controls for Vocabulary confidence threshold tuning and clip inference latency display.

### Established Patterns
- Signer-independent splits (`GroupShuffleSplit` / WLASL `split` + `signer_id`) must partition source clips *before* symmetric mirroring or speed/scale augmentation to prevent twin leakage.
- Keyboard shortcuts must check `isEditableTarget` / input focus and reset cleanly on `window.blur` or camera/mode transitions.
- All new frontend modules must be added to `frontend/src/__tests__/privacy.test.ts` to enforce the zero-streaming privacy constraint.

### Integration Points
- `frontend/src/types/inference.ts` & `frontend/src/workers/inference.worker.ts`: Add `INIT_VOCAB`, `CLASSIFY_CLIP`, and `VOCAB_RESULT` message contracts.
- `frontend/src/App.tsx`: Mount `ModeSwitcher` (`Fingerspelling` | `Vocabulary`), conditionally render `PushToSignButton` + `VocabularyCard` while keeping `FingerspellingBuffer` text preserved across switches.

</code_context>

<specifics>
## Specific Ideas

- **Smoke-test first, real weights seamless:** Just like Phase 3's J/Z pipeline, `--bootstrap-synthetic` lets CI and browser E2E verification run immediately while `extract_wlasl_landmarks.py` / `prepare_wlasl_data.py` support dropping in `dataset/WLASL100/` (`WLASL_v0.3.json` + `videos/*.mp4`).
- **Recent gloss chips:** Keeping a compact chip strip of recent recognized glosses (with Clear) bridges cleanly into Phase 5's editable token stream (`INT-01`, `INT-02`).

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed strictly within Phase 4 scope (`SGN-01`, `SGN-02`, `SGN-03`). Structured intermediate JSON, FastAPI LLM translation, and Web Speech TTS remain in Phase 5; formal signer-independent metrics and `DATASET_CARD.md` remain in Phase 6.

</deferred>

---

*Phase: 04-isolated-vocabulary-recognition*
*Context gathered: 2026-12-10*
