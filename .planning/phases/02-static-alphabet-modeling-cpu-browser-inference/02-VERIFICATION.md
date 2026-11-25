---
phase: 02-static-alphabet-modeling-cpu-browser-inference
verified: 2026-11-25T13:03:45Z
status: passed
score: 12/12 must-haves verified
covered_files:
  - .planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-01-PLAN.md
  - .planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-01-SUMMARY.md
  - .planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-02-PLAN.md
  - .planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-02-SUMMARY.md
  - .planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-03-PLAN.md
  - .planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-03-SUMMARY.md
  - data/models/alphabet_mlp_metrics.json
  - frontend/package-lock.json
  - frontend/package.json
  - frontend/public/models/alphabet_classes.json
  - frontend/public/models/alphabet_mlp.onnx
  - frontend/public/wasm/ort-wasm-simd.wasm
  - frontend/public/wasm/ort-wasm.wasm
  - frontend/src/App.tsx
  - frontend/src/__tests__/LiveAlphabetCard.test.tsx
  - frontend/src/__tests__/SensitivityControls.test.tsx
  - frontend/src/__tests__/dashboardIntegration.test.tsx
  - frontend/src/__tests__/privacy.test.ts
  - frontend/src/components/LatencyBadge.tsx
  - frontend/src/components/LiveAlphabetCard.tsx
  - frontend/src/components/SensitivitySlider.tsx
  - frontend/src/features/__tests__/alphabetClassifier.test.ts
  - frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts
  - frontend/src/hooks/useAlphabetClassifier.ts
  - frontend/src/types/inference.ts
  - frontend/src/workers/__tests__/inference.worker.test.ts
  - frontend/src/workers/inference.worker.ts
  - frontend/vite.config.ts
  - pyproject.toml
  - requirements-lock.txt
  - scripts/export_onnx.py
  - scripts/extract_landmarks.py
  - scripts/test_webcam.py
  - scripts/train_alphabet.py
  - src/asl/models/__init__.py
  - src/asl/models/alphabet_mlp.py
  - tests/test_alphabet_model.py
  - tests/test_dataset_extraction.py
  - tests/test_onnx_export.py
covered_digest: "v4:sha256:746ae54e045aca61344df64bc1330ef08e4be626ffeeacaa1b12dfc64e83a4a6"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: human_needed
  previous_score: 12/12
  gaps_closed: []
  gaps_remaining: []
  regressions: []
decision_coverage:
  honored: 9
  total: 9
  not_honored: []
---

# Phase 02: Static Alphabet Modeling & CPU Browser Inference Verification Report

**Phase Goal:** As a user, I want to hold static ASL alphabet handshapes in front of the camera, so that I receive immediate, confident letter classifications on CPU without UI lag while resting or uncertain poses are detected as idle.  
**Verified:** 2026-11-25T13:03:45Z  
**Status:** passed  
**Re-verification:** Yes — refreshed after post-verification security remediations (`5aa3b74`), completed human UAT (`b628279`, 5/5 passed), UI review (`0cf0a4a`), and security sign-off (`7ca7d5e`, `threats_open: 0`)

---

## User Flow Coverage

User story: «As a user, I want to hold static ASL alphabet handshapes in front of the camera, so that I receive immediate, confident letter classifications on CPU without UI lag while resting or uncertain poses are detected as idle.» (`user-story.validate`: `valid: true`)

| Step | Expected | Evidence in Codebase & UAT | Status |
|------|----------|----------------------------|--------|
| **1. Application Load & WASM Initialization** | Dark-mode dashboard loads with camera preview on left, Alphabet Recognition card on right displaying standby / "Initializing WASM Engine...", and sensitivity slider defaulted to 70%. | [App.tsx](file:///home/rouqh/asl3/frontend/src/App.tsx#L266-L279), [LiveAlphabetCard.tsx](file:///home/rouqh/asl3/frontend/src/components/LiveAlphabetCard.tsx#L82-L89), [SensitivitySlider.tsx](file:///home/rouqh/asl3/frontend/src/components/SensitivitySlider.tsx#L40-L62), [dashboardIntegration.test.tsx](file:///home/rouqh/asl3/frontend/src/__tests__/dashboardIntegration.test.tsx#L10-L63), [vite.config.ts](file:///home/rouqh/asl3/frontend/vite.config.ts#L11-L55) | ✓ VERIFIED |
| **2. Camera Feed Activation & Zero-Presence Idle** | Camera connects and live feed starts; when no hands are in view, zero-presence bypass triggers instantly on main thread, card displays "IDLE" with "Position hand in camera frame", and CPU latency reads 0.0ms. | [App.tsx](file:///home/rouqh/asl3/frontend/src/App.tsx#L77-L85), [useAlphabetClassifier.ts](file:///home/rouqh/asl3/frontend/src/hooks/useAlphabetClassifier.ts#L142-L152), [LiveAlphabetCard.tsx](file:///home/rouqh/asl3/frontend/src/components/LiveAlphabetCard.tsx#L95-L99), [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L20-L23) (Test 2 `pass`) | ✓ VERIFIED |
| **3. Confident Static ASL Letter Recognition** | Signer holds any of the 24 static ASL letter handshapes (e.g. 'A', 'B', 'C', 'L', 'V', 'Y'); within < 10ms, Web Worker evaluates 128-float tensor and renders prominent glyph with color-coded confidence bar (emerald >= 85%, cyan 70–84%) and top-3 candidate runner-ups. | [inference.worker.ts](file:///home/rouqh/asl3/frontend/src/workers/inference.worker.ts#L188-L214), [LiveAlphabetCard.tsx](file:///home/rouqh/asl3/frontend/src/components/LiveAlphabetCard.tsx#L100-L156), [LiveAlphabetCard.test.tsx](file:///home/rouqh/asl3/frontend/src/__tests__/LiveAlphabetCard.test.tsx#L7-L63), [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L15-L18) (Test 1 `pass`) | ✓ VERIFIED |
| **4. Ambiguous/Transitional Pose & Sensitivity Filtering** | Signer lowers hand or forms an ambiguous/transitional handshape below configured threshold (or signs 'nothing'); card displays "UNCERTAIN" ("Handshape confidence below threshold") without firing false letters, while top-3 candidates remain visible. | [inference.worker.ts](file:///home/rouqh/asl3/frontend/src/workers/inference.worker.ts#L57-L91), [LiveAlphabetCard.tsx](file:///home/rouqh/asl3/frontend/src/components/LiveAlphabetCard.tsx#L90-L94), [alphabetClassifier.test.ts](file:///home/rouqh/asl3/frontend/src/features/__tests__/alphabetClassifier.test.ts#L137-L182), [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L25-L28) (Test 3 `pass`) | ✓ VERIFIED |
| **5. Dynamic Sensitivity Adjustment** | User adjusts sensitivity slider (50%–90%, step 5%); threshold updates dynamically in Web Worker without reloading model; clicking reset restores 70% default. | [SensitivitySlider.tsx](file:///home/rouqh/asl3/frontend/src/components/SensitivitySlider.tsx#L40-L62), [App.tsx](file:///home/rouqh/asl3/frontend/src/App.tsx#L46-L48), [useAlphabetClassifier.ts](file:///home/rouqh/asl3/frontend/src/hooks/useAlphabetClassifier.ts#L118-L127), [SensitivityControls.test.tsx](file:///home/rouqh/asl3/frontend/src/__tests__/SensitivityControls.test.tsx#L14-L71), [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L30-L33) (Test 4 `pass`) | ✓ VERIFIED |
| **6. CPU WASM Telemetry & Smooth Responsiveness** | CPU telemetry badge in card header displays sub-10ms execution latency (`X.Xms • CPU WASM`) while drop-frame backpressure ensures video and UI maintain smooth >= 20–30 FPS without stutter. | [LatencyBadge.tsx](file:///home/rouqh/asl3/frontend/src/components/LatencyBadge.tsx#L10-L28), [useAlphabetClassifier.ts](file:///home/rouqh/asl3/frontend/src/hooks/useAlphabetClassifier.ts#L154-L165), [useAlphabetClassifier.test.ts](file:///home/rouqh/asl3/frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts#L110-L197), [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L35-L38) (Test 5 `pass`) | ✓ VERIFIED |
| **Outcome: Immediate, Confident CPU Browser Classification** | End-to-end perception-to-classification pipeline delivers verified sub-10ms CPU WASM inference for 24 static letters with idle/uncertain rejection and Macro-F1 >= 0.90 (measured 0.9652 on 4,500 test samples; 0.9631 on 4,222 deduplicated test samples). | [alphabet_mlp_metrics.json](file:///home/rouqh/asl3/data/models/alphabet_mlp_metrics.json#L1-L8), [test_onnx_export.py](file:///home/rouqh/asl3/tests/test_onnx_export.py#L64-L94), 21/21 pytest, 108/108 vitest, 5/5 UAT passed | ✓ VERIFIED |

---

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | PyTorch Multi-Layer Perceptron (128 -> 256 -> 128 -> 25) achieves Macro-F1 >= 0.90 across all 25 classes on test partition per ALP-01. | ✓ VERIFIED | [alphabet_mlp_metrics.json](file:///home/rouqh/asl3/data/models/alphabet_mlp_metrics.json#L1-L8) records Accuracy = `0.9651`, Macro-Precision = `0.9659`, Macro-Recall = `0.9651`, Macro-F1 = `0.9652` on 4,500 test samples (note: supersedes pre-CR-01 `97.07%` figure in `02-01-SUMMARY.md` after leak-free re-split in `3fe1653`). Independent ONNX test-set evaluation confirmed `0.9651` Accuracy / `0.9652` Macro-F1 across all 4,500 samples and `0.9635` Accuracy / `0.9631` Macro-F1 across 4,222 strictly deduplicated samples (excluding 278 exact duplicate Kaggle dataset images). [train_alphabet.py](file:///home/rouqh/asl3/scripts/train_alphabet.py#L88-L100) enforces `torch.isfinite(loss)` and finite parameter weights per `5aa3b74`. |
| 2 | Symmetric hand invariance augmentation mirrors normalized coordinates (x -> -x) and swaps Slot 0 Left (indices 0..63) and Slot 1 Right (indices 64..127) to eliminate handedness bias per D-03. | ✓ VERIFIED | Implemented in [extract_landmarks.py](file:///home/rouqh/asl3/scripts/extract_landmarks.py#L54-L88) (`mirror_normalized_tensor`) and applied independently after stratified `train_test_split` ([extract_landmarks.py](file:///home/rouqh/asl3/scripts/extract_landmarks.py#L213-L241)). All 6 tests in [test_dataset_extraction.py](file:///home/rouqh/asl3/tests/test_dataset_extraction.py#L16-L137) pass. |
| 3 | ONNX export serializes model to Opset 17 with dynamic batch axis and passes numerical parity check (\|y_pytorch - y_onnx\| < 1e-5) across all 25 logits on CPU test vectors. | ✓ VERIFIED | [export_onnx.py](file:///home/rouqh/asl3/scripts/export_onnx.py#L82-L132) loads checkpoint with `weights_only=True`, exports Opset 17 with `dynamic_axes`, validates with `onnx.checker.check_model`, and verifies numerical parity (`< 1e-5`). All 3 tests in [test_onnx_export.py](file:///home/rouqh/asl3/tests/test_onnx_export.py#L17-L94) pass; live CPU ONNX spot check confirmed dynamic batch `[1, 25]` and `[4, 25]` shapes in `0.244ms`. |
| 4 | Model inference executes locally in the web browser on consumer CPU hardware using onnxruntime-web WASM with SIMD optimization without WebGPU dependencies per DEP-01. | ✓ VERIFIED | [inference.worker.ts](file:///home/rouqh/asl3/frontend/src/workers/inference.worker.ts#L10-L11) configures `ort.env.wasm.wasmPaths = '/wasm/'`, `numThreads = 1`, and `executionProviders: ['wasm']`. Local WASM binaries reside in `frontend/public/wasm/` and `frontend/dist/wasm/`. Hardened [vite.config.ts](file:///home/rouqh/asl3/frontend/vite.config.ts#L11-L55) (`5aa3b74`) confines `/wasm/` dev serving strictly to `public/wasm/` regular `.wasm`/`.mjs`/`.js` files. Confirmed in [inference.worker.test.ts](file:///home/rouqh/asl3/frontend/src/workers/__tests__/inference.worker.test.ts#L68-L94) and [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L35-L38). |
| 5 | ONNX model evaluation runs in a dedicated Web Worker (inference.worker.ts) off the main React rendering thread per DEP-02. | ✓ VERIFIED | [useAlphabetClassifier.ts](file:///home/rouqh/asl3/frontend/src/hooks/useAlphabetClassifier.ts#L236-L239) spawns `new Worker(new URL('../workers/inference.worker.ts', import.meta.url), { type: 'module' })` and [vite build](file:///home/rouqh/asl3/frontend/dist/assets/) bundles a separate `inference.worker-C1CV1wr4.js` chunk (`420.36 kB`). All 8 tests in `inference.worker.test.ts` pass. |
| 6 | Non-blocking drop-frame backpressure mechanism drops intermediate frames when the Web Worker is busy evaluating, guaranteeing zero event queue latency buildup per D-08. | ✓ VERIFIED | Behavior-dependent transition implemented in [useAlphabetClassifier.ts](file:///home/rouqh/asl3/frontend/src/hooks/useAlphabetClassifier.ts#L100-L109) & [lines 154-165](file:///home/rouqh/asl3/frontend/src/hooks/useAlphabetClassifier.ts#L154-L165) (`this.isBusy` drops frames while busy, resets on `RESULT`, `ERROR`, `onerror`, `terminate()`). Exercised by named Vitest tests (`"drops intermediate frames when worker is busy evaluating"` and `"resets isBusy to false when worker responds with RESULT..."`) and confirmed smooth in [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L35-L38). |
| 7 | Hardware zero-presence bypass inspects presence flags at tensor indices 63 and 127 in both client hook and Web Worker, emitting Idle immediately and skipping ONNX forward passes when no hands are in view per D-05. | ✓ VERIFIED | Behavior-dependent invariant implemented on main thread ([useAlphabetClassifier.ts](file:///home/rouqh/asl3/frontend/src/hooks/useAlphabetClassifier.ts#L142-L152)) and in worker ([inference.worker.ts](file:///home/rouqh/asl3/frontend/src/workers/inference.worker.ts#L46-L48), [lines 174-186](file:///home/rouqh/asl3/frontend/src/workers/inference.worker.ts#L174-L186)). Exercised by named Vitest tests (`"bypasses worker dispatch and resets to idle..."` and `"skips ONNX execution and emits idle immediately on zero-presence tensor"`) and confirmed in [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md#L20-L23). |
| 8 | LiveAlphabetCard renders a prominent 48px display glyph with color-coded confidence bar (emerald >= 0.85, cyan 0.70-0.84, amber < 0.70) and top-3 candidate runner-up probabilities per D-06 and ALP-01. | ✓ VERIFIED | Implemented in [LiveAlphabetCard.tsx](file:///home/rouqh/asl3/frontend/src/components/LiveAlphabetCard.tsx#L24-L44) and [lines 100-156](file:///home/rouqh/asl3/frontend/src/components/LiveAlphabetCard.tsx#L100-L156) (`predicted-letter-glyph`, emerald/cyan/amber themes, clamped 3-column runner-up grid, pure JSX text nodes). All 9 tests in `LiveAlphabetCard.test.tsx` pass and live signing passed in `02-UAT.md` Test 1. |
| 9 | SensitivitySlider provides interactive range adjustment from 0.50 to 0.90 (step 0.05) with default reset to 70% per D-04. | ✓ VERIFIED | Implemented in [SensitivitySlider.tsx](file:///home/rouqh/asl3/frontend/src/components/SensitivitySlider.tsx#L40-L62) and wired in [App.tsx](file:///home/rouqh/asl3/frontend/src/App.tsx#L46-L48) (`handleThresholdChange` with `< 1e-4` epsilon guard in `5aa3b74`) and [App.tsx](file:///home/rouqh/asl3/frontend/src/App.tsx#L275-L279). Tested in `SensitivityControls.test.tsx` (5/5 slider tests) and `02-UAT.md` Test 4 (`pass`). |
| 10 | Live CPU telemetry badge displays inference latency in milliseconds and CPU WASM status using fixed tabular font per D-09. | ✓ VERIFIED | Implemented in [LatencyBadge.tsx](file:///home/rouqh/asl3/frontend/src/components/LatencyBadge.tsx#L10-L28) rendering `{displayLatency}ms • CPU WASM` with `font-mono`. Tested in `SensitivityControls.test.tsx` (3/3 badge tests) and `02-UAT.md` Test 5 (`pass`). |
| 11 | Dashboard layout positions LiveAlphabetCard prominently at the top of the right column adjacent to the video feed with the technical NormalizationInspector collapsible underneath it per D-07. | ✓ VERIFIED | Verified in [App.tsx](file:///home/rouqh/asl3/frontend/src/App.tsx#L265-L307) (`LiveAlphabetCard`, `SensitivitySlider`, then collapsible `NormalizationInspector` defaulting to `isInspectorOpen = false`). All 5 tests in `dashboardIntegration.test.tsx` pass. |
| 12 | All empty, loading, error, idle, and uncertain states conform to the UI Design Contract and copywriting specifications per UI-SPEC. | ✓ VERIFIED | All 6 states (`error`, `standby`, `loading`, `uncertain`, `idle`, `confident`), semantic confidence color themes (`emerald >= 0.85`, `cyan 0.70–0.84`, `amber < 0.70`, `rose` error), and clamped 3-column runner-ups are implemented in [LiveAlphabetCard.tsx](file:///home/rouqh/asl3/frontend/src/components/LiveAlphabetCard.tsx#L77-L156) matching the exact copy and classes specified in `02-03-PLAN.md` Task 1 (`"Initializing WASM Engine..."`, `"IDLE"`/`"Position hand in camera frame"`, `"UNCERTAIN"`/`"Handshape confidence below threshold"`, `text-6xl font-black font-mono`), verified by `LiveAlphabetCard.test.tsx` (9/9) and `02-UAT.md` (5/5). Note: `02-UI-REVIEW.md` (`0cf0a4a`) logged non-blocking visual/typography/copywriting polish deltas against `02-UI-SPEC.md` (see Advisory / Anti-Patterns below). |

**Score:** 12/12 must-haves verified (0 present, behavior-unverified)

---

### Advisory (New Scope, Unevidenced)

New-scope findings from Step 7 and existing phase audits that do not fail any Phase 02 ROADMAP Success Criterion or carry deterministic blocking test failures — reported for transparency and optional future polish:

| # | Finding | Category | Why Advisory |
|---|---------|----------|--------------|
| 1 | `useAlphabetClassifier.ts` `terminate()` sets `this.isReady = false` without resetting React hook `state` when `enabled` flips `true -> false` (`Camera Standby`), which can leave prior confidence bar / runner-ups / latency visible below `"Camera Standby"` if stopped mid-sign (also flagged in `02-UI-REVIEW.md` Pillar 6). | other | Pre-existing in `useAlphabetClassifier.ts` (unmodified since initial `02-VERIFICATION.md`); all 3 ROADMAP SCs operate with active camera (`isZeroPresence` resets idle cleanly when hands lower), and 02-UAT.md passed 5/5. |
| 2 | `dataset/ASL_Alphabet_Dataset/asl_alphabet_train` contains exact binary duplicate JPEG files (~3,000+ duplicates per sampled class `M`/`R`/`U`), resulting in 278 exact active vector overlaps between `alphabet_train.npz` and `alphabet_test.npz` even though `extract_landmarks.py` splits before `D-03` mirroring. | other | Pre-existing in `extract_landmarks.py` (unmodified since `3fe1653`); empirical ONNX re-evaluation on the strictly deduplicated 4,222-sample test set yields `0.9635` Accuracy and `0.9631` Macro-F1 (still well above `ALP-01` `>= 0.90`). Recommended to deduplicate by file hash in Phase 6 academic benchmarks. |
| 3 | `02-UI-REVIEW.md` (`0cf0a4a`, score 11/24) noted typography scale (`text-6xl font-black` vs `48px/600`, `text-[11px]`/`text-[10px]`), copywriting prose (`"IDLE"` vs `"No Hand Detected"`, `"Start Feed"` vs `"Start Camera Feed"`), fractional `.5` spacing utilities, and inherited Phase 01 CDN Tailwind tag in `frontend/index.html`. | architectural | `LiveAlphabetCard.tsx` followed `02-03-PLAN.md` Task 1 verbatim and passed 5/5 human UAT (`02-UAT.md`); `frontend/index.html` is unmodified from Phase 01. |
| 4 | `scripts/test_webcam.py` emits a non-fatal Matplotlib cache warning when `~/.config/matplotlib` is read-only because `os.environ.setdefault("MPLCONFIGDIR", "/tmp")` is not set before importing `mediapipe` (unlike `scripts/extract_landmarks.py`). | other | Falls back automatically to `/tmp/matplotlib-*` and imports/compiles cleanly; standalone developer utility outside browser inference path. |

---

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `scripts/extract_landmarks.py` | Offline landmark extraction and symmetric hand augmentation | ✓ VERIFIED | 310 lines; implements MediaPipe extraction, `normalize_frame`, `mirror_normalized_tensor`, and split-before-augmentation (`CR-01`, `WR-03`). |
| `src/asl/models/__init__.py` | Models package exports | ✓ VERIFIED | 5 lines; exports `AlphabetMLP`, `NUM_CLASSES`, `INPUT_DIM`. |
| `src/asl/models/alphabet_mlp.py` | PyTorch MLP model architecture (128 -> 256 -> 128 -> 25) | ✓ VERIFIED | 47 lines; defines `AlphabetMLP` with ReLU and Dropout(0.2). |
| `scripts/train_alphabet.py` | Training script with early stopping, finite checks, and Macro-F1 evaluation | ✓ VERIFIED | 319 lines; AdamW, gradient clipping, finite loss/weight guards (`5aa3b74`), `allow_pickle=False`, `macro_f1 >= 0.90` assert. |
| `scripts/export_onnx.py` | ONNX Opset 17 export and numerical parity checker | ✓ VERIFIED | 178 lines; `weights_only=True`, Opset 17 dynamic batch axis, `onnx.checker.check_model`, `< 1e-5` CPU parity check. |
| `scripts/test_webcam.py` | Standalone OpenCV webcam verification utility | ✓ VERIFIED | 145 lines (`e45334a`, hardened `5aa3b74`); local `cv2.VideoCapture(0)`, model/class existence & length parity checks, `try...finally` teardown. |
| `data/models/alphabet_mlp_metrics.json` | Training metrics recording Macro-F1 >= 0.90 | ✓ VERIFIED | 202 lines; full 25-class report with `macro_f1: 0.9652`, `accuracy: 0.9651`, `best_epoch: 24`. |
| `frontend/public/models/alphabet_mlp.onnx` | ONNX Opset 17 model weights file | ✓ VERIFIED | 271 KB binary; passes `onnx.checker.check_model`; dynamic `[batch_size, 128] -> [batch_size, 25]`; 0.9652 Macro-F1 on test set. |
| `frontend/public/models/alphabet_classes.json` | 25-class label mapping JSON | ✓ VERIFIED | 25 classes (`A`–`Y` excluding `J`/`Z` + `nothing`), verified against `TARGET_CLASSES`. |
| `frontend/public/wasm/ort-wasm-simd.wasm` | ONNX Runtime Web WASM SIMD binary | ✓ VERIFIED | 15 MB regular file in `frontend/public/wasm/` (also copied into `frontend/dist/wasm/` by Vite build). |
| `frontend/public/wasm/ort-wasm.wasm` | ONNX Runtime Web WASM fallback binary | ✓ VERIFIED | 15 MB regular file in `frontend/public/wasm/` (also copied into `frontend/dist/wasm/` by Vite build). |
| `frontend/package.json` & `frontend/package-lock.json` | Pinned frontend dependencies (`onnxruntime-web`, `lucide-react`, `react`) | ✓ VERIFIED | Pins `onnxruntime-web@^1.31.1` (`1.31.1` locked with SHA-512 integrity in `package-lock.json`). |
| `frontend/vite.config.ts` | Vite & Vitest config with confined `wasmStaticServer` middleware | ✓ VERIFIED | 66 lines (`c4712d9`, hardened `5aa3b74`); `decodeURIComponent` guard, `startsWith(wasmDir + path.sep)` check (`403`), regular-file check (`404`), `.wasm`/`.mjs`/`.js` allowlist (`403`), excludes `onnxruntime-web` from `optimizeDeps`. |
| `pyproject.toml` & `requirements-lock.txt` | Pinned Python ML dependencies with SHA-256 lockfile | ✓ VERIFIED | `pyproject.toml` pins all 7 runtime + `pytest==9.2.0` packages; `requirements-lock.txt` (1,278 lines) records SHA-256 hashes for 62 resolved packages (`5aa3b74`). |
| `frontend/src/types/inference.ts` | TypeScript interface definitions and threshold constants | ✓ VERIFIED | 46 lines; exports `RunnerUpCandidate`, `ClassificationResult`, `WorkerInMessage`, `WorkerOutMessage`, threshold bounds (`0.50`–`0.90`, default `0.70`, step `0.05`). |
| `frontend/src/workers/inference.worker.ts` | Web Worker running onnxruntime-web WASM SIMD | ✓ VERIFIED | 234 lines; handles `INIT`, `SET_THRESHOLD`, `CLASSIFY`, `Float32Array(128)` type/length guard (`T-02-04`), max-subtracted softmax, `isZeroPresence`, `rankCandidates`. |
| `frontend/src/hooks/useAlphabetClassifier.ts` | React hook & controller managing worker, drop-frame backpressure, and bypass | ✓ VERIFIED | 265 lines; implements `AlphabetClassifierController` (`isBusy`, `isReady`, `setThreshold`, `processFrame`, `terminate`) and `useAlphabetClassifier`. |
| `frontend/src/components/LiveAlphabetCard.tsx` | Recognition card component with prominent glyph and runner-ups | ✓ VERIFIED | 159 lines; error, standby, loading, uncertain, idle, and confident states; semantic emerald/cyan/amber themes; clamped 3-column runner-up grid; pure JSX text nodes. |
| `frontend/src/components/SensitivitySlider.tsx` | Sensitivity slider component (50%–90%, step 5%) | ✓ VERIFIED | 65 lines; bounded range input, percentage readout, accessible labels, epsilon-checked 70% reset CTA. |
| `frontend/src/components/LatencyBadge.tsx` | Telemetry badge displaying CPU WASM latency | ✓ VERIFIED | 29 lines; formats `X.Xms • CPU WASM` in `font-mono`. |
| `frontend/src/App.tsx` | Integrated dashboard layout | ✓ VERIFIED | 424 lines (`5aa3b74` added `useCallback` memoization and epsilon-gated `handleThresholdChange`); wires `useAlphabetClassifier`, `LiveAlphabetCard`, `SensitivitySlider`, and collapsible `NormalizationInspector`. |

---

### Key Link Verification

| From | To | Via | Status | Details |
|------|----|-----|--------|---------|
| `scripts/extract_landmarks.py` | `src/asl/features/normalization.py` | `from asl.features.normalization import ...` | ✓ WIRED | Lines 27–33 import `FEATURE_VECTOR_SIZE`, `FLOATS_PER_COORDINATE`, `FLOATS_PER_HAND`, `POINTS_PER_HAND`, `normalize_frame`; invoked at line 129. |
| `scripts/train_alphabet.py` | `src/asl/models/alphabet_mlp.py` | `from asl.models.alphabet_mlp import ...` | ✓ WIRED | Line 23 imports `INPUT_DIM`, `NUM_CLASSES`, `AlphabetMLP`; instantiated at line 62. |
| `scripts/export_onnx.py` | `frontend/public/models/alphabet_mlp.onnx` | `torch.onnx.export` | ✓ WIRED | Lines 89–103 export Opset 17 with dynamic `batch_size` to `onnx_output_path` (`frontend/public/models/alphabet_mlp.onnx`). |
| `scripts/export_onnx.py` | `frontend/public/models/alphabet_classes.json` | `json.dump` | ✓ WIRED | Lines 129–130 serialize canonical 25-class array to `classes_json_path`. |
| `scripts/test_webcam.py` | `frontend/public/models/alphabet_mlp.onnx` & `asl.features.normalization` | `ort.InferenceSession` & `normalize_frame` | ✓ WIRED | Lines 19, 21–23, 41, 98, 108 load local ONNX/classes/landmarker and run `normalize_frame` + `ort_session.run`. |
| `frontend/vite.config.ts` | `frontend/public/wasm/` | `wasmStaticServer` middleware | ✓ WIRED | Lines 11–55 serve `/wasm/*` requests strictly from `path.resolve(__dirname, 'public', 'wasm')` with traversal and extension checks. |
| `frontend/src/workers/inference.worker.ts` | `frontend/public/models/alphabet_mlp.onnx` | `ort.InferenceSession.create` | ✓ WIRED | Lines 129–131 instantiate session from `data.modelUrl` (`/models/alphabet_mlp.onnx`) with `{ executionProviders: ['wasm'] }`. |
| `frontend/src/workers/inference.worker.ts` | `frontend/public/models/alphabet_classes.json` | `fetch` in `INIT` handler | ✓ WIRED | Lines 122–127 fetch `/models/alphabet_classes.json` and store `classes`. |
| `frontend/src/hooks/useAlphabetClassifier.ts` | `frontend/src/workers/inference.worker.ts` | `new Worker(new URL(...))` | ✓ WIRED | Lines 236–240 spawn worker and dispatch `INIT`, `SET_THRESHOLD`, `CLASSIFY` messages. |
| `frontend/src/App.tsx` | `frontend/src/hooks/useAlphabetClassifier.ts` | `useAlphabetClassifier(...)` | ✓ WIRED | Lines 78–85 pass `normalizedTensor`, `threshold`, and `enabled: isStreaming`. |
| `frontend/src/App.tsx` | `frontend/src/components/LiveAlphabetCard.tsx` | JSX prop binding | ✓ WIRED | Lines 267–272 pass `alphabetResult`, `isClassifierReady`, `classifierError`, `isCameraActive`. |
| `frontend/src/App.tsx` | `frontend/src/components/SensitivitySlider.tsx` | JSX prop binding | ✓ WIRED | Lines 275–279 bind `threshold`, `handleThresholdChange`, `disabled={!isClassifierReady}`. |
| `frontend/src/components/LiveAlphabetCard.tsx` | `frontend/src/components/LatencyBadge.tsx` | JSX child component | ✓ WIRED | Line 72 renders `<LatencyBadge latencyMs={latencyMs} isIdle={isPureIdle} />`. |

---

### Data-Flow Trace (Level 4)

| Artifact | Data Variable | Source | Produces Real Data | Status |
|----------|---------------|--------|--------------------|--------|
| `scripts/train_alphabet.py` | `test_features`, `test_labels` | Kaggle ASL Alphabet `.npz` archives (`data/features/alphabet_test.npz`) | Yes: 4,500 real evaluation tensors (`[4500, 128]`) | ✓ FLOWING |
| `frontend/public/models/alphabet_mlp.onnx` | model weights | Trained `AlphabetMLP` checkpoint `data/models/alphabet_mlp.pth` | Yes: real float32 weights achieving 0.9652 Macro-F1 (0.9631 deduplicated) | ✓ FLOWING |
| `frontend/src/workers/inference.worker.ts` | `rawLogits` | `session.run({ [inputName]: inputTensor })` | Yes: real ONNX forward inference on `Float32Array(128)` | ✓ FLOWING |
| `frontend/src/workers/inference.worker.ts` | `probs` | `softmax(rawLogits)` -> `rankCandidates(...)` | Yes: normalized 25-class probability distribution + top-3 runner-ups | ✓ FLOWING |
| `frontend/src/hooks/useAlphabetClassifier.ts` | `normalizedTensor` | `normalizeFrame(handDetections)` in `App.tsx` from MediaPipe live frames | Yes: live 128-float coordinate array | ✓ FLOWING |
| `frontend/src/components/LiveAlphabetCard.tsx` | `predictedLabel`, `confidence`, `runnerUps`, `latencyMs` | `useAlphabetClassifier().result` | Yes: dynamic prediction, confidence bar, runner-ups, and latency | ✓ FLOWING |

---

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|----------|---------|--------|--------|
| Full Python test suite (extraction, MLP, parity, ONNX export) | `.venv/bin/pytest -v` | 21 passed in 2.61s (0 skipped, 0 failed) | ✓ PASS |
| Full Frontend Vitest suite (all Phase 01 & 02 suites) | `npm test` | 12 test files passed, 108 tests passed in 777ms | ✓ PASS |
| Cross-language mathematical parity rig | `npm run test:parity` | 9 Pytest + 14 Vitest parity tests passed (exit 0) | ✓ PASS |
| Frontend TypeScript typecheck & Vite production bundle | `npm --prefix frontend run build` | `tsc && vite build` built in 2.27s (`dist/assets/inference.worker-C1CV1wr4.js`, `dist/models/`, `dist/wasm/` present) | ✓ PASS |
| ONNX dynamic batch shape & CPU inference latency check | `.venv/bin/python` `ort.InferenceSession` batch `[1,128]` & `[4,128]` | Output shapes `(1, 25)` & `(4, 25)`, CPU single-frame inference `0.244ms` | ✓ PASS |
| ONNX test-set evaluation (full & deduplicated) | `.venv/bin/python` `ort.InferenceSession` vs `data/features/alphabet_test.npz` | Full 4,500: Acc `0.9651`, Macro-F1 `0.9652`; Deduplicated 4,222: Acc `0.9635`, Macro-F1 `0.9631` | ✓ PASS |
| Worker INIT & READY protocol (single-named test) | `npx --prefix frontend vitest run src/workers/__tests__/inference.worker.test.ts -t "successfully instantiates session and emits READY"` | 1 passed (900ms total) | ✓ PASS |
| Non-blocking drop-frame backpressure (single-named test) | `npx --prefix frontend vitest run src/hooks/__tests__/useAlphabetClassifier.test.ts -t "drops intermediate frames when worker is busy evaluating"` | 1 passed (910ms total) | ✓ PASS |
| Main-thread zero-presence bypass (single-named test) | `npx --prefix frontend vitest run src/hooks/__tests__/useAlphabetClassifier.test.ts -t "bypasses worker dispatch and resets to idle"` | 1 passed (906ms total) | ✓ PASS |
| Worker zero-presence bypass (single-named test) | `npx --prefix frontend vitest run src/features/__tests__/alphabetClassifier.test.ts -t "skips ONNX execution and emits idle immediately on zero-presence tensor"` | 1 passed (959ms total) | ✓ PASS |
| `scripts/test_webcam.py` compile & import sanity | `PYTHONPATH=src .venv/bin/python -m py_compile scripts/test_webcam.py && ... import scripts.test_webcam` | Compiled & imported cleanly (`CLASSES_PATH` resolved) | ✓ PASS |
| Phase 02 commit provenance check | `gsd_run query verify.commits 5aa3b74 b628279 7ca7d5e 3fe1653 610fd01 74bb872` | `all_valid: true` (6/6 valid) | ✓ PASS |

---

### Probe Execution

No probes declared for Phase 02. (Probes skipped: non-probe phase).

---

### Decision Coverage

All trackable CONTEXT.md decisions are honored by shipped artifacts. (`check.decision-coverage-verify`: `9/9` honored, `not_honored: []`, `blocking: false`).

---

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|-------------|--------|----------|
| **ALP-01** | 02-01, 02-03 | System classifies 24 static ASL alphabet letters (A–Z excluding J and Z) from normalized hand landmarks with predicted label and confidence score. | ✓ SATISFIED | `AlphabetMLP` trained across 25 classes (`A`–`Y` excluding `J`/`Z` + `nothing`) achieves `0.9652` Macro-F1 (`0.9631` deduplicated); exported to ONNX Opset 17 (`< 1e-5` parity); `LiveAlphabetCard` renders glyph + score; confirmed in `02-UAT.md` Test 1. |
| **ALP-03** | 02-02, 02-03 | System detects an idle or uncertain state when confidence falls below threshold (< 0.70) or hands are lowered, preventing spurious letter classifications. | ✓ SATISFIED | Dual-layer zero-presence bypass (`tensor[63] === 0 && tensor[127] === 0`) + `rankCandidates` mapping `nothing` and `< threshold` to `isIdle: true, predictedLabel: null` with top-3 runner-ups; confirmed in `02-UAT.md` Tests 2, 3, 4. |
| **DEP-01** | 02-02 | Model inference executes locally in the web browser on consumer CPU hardware using ONNX Runtime Web WASM with SIMD optimization. | ✓ SATISFIED | `inference.worker.ts` initializes `ort.InferenceSession` with `executionProviders: ['wasm']`, `wasmPaths = '/wasm/'`, `numThreads = 1`; local WASM binaries bundled in `public/wasm/` and `dist/wasm/`, served securely via `wasmStaticServer` in `vite.config.ts`; confirmed in `02-UAT.md` Test 5. |
| **DEP-02** | 02-02, 02-03 | MediaPipe landmark extraction and ONNX model evaluation run in a dedicated Web Worker to maintain UI fluidity at >= 20–30 FPS without main thread blocking. | ✓ SATISFIED | ONNX inference runs off-thread in `inference.worker.ts` with drop-frame `isBusy` backpressure in `useAlphabetClassifier.ts`; frames stay local in RAM (`privacy.test.ts`); confirmed smooth in `02-UAT.md` Test 5. |

Orphaned requirements check against `.planning/REQUIREMENTS.md`: `ALP-01`, `ALP-03`, `DEP-01`, `DEP-02` are all claimed in Phase 02 plans (0 orphaned).

---

### Security Gate

Verified via [02-SECURITY.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-SECURITY.md) (`7ca7d5e`, `status: verified`, `threats_open: 0`) following security remediation commit `5aa3b74` (`pyproject.toml` pins, `requirements-lock.txt` SHA-256 hashes, `scripts/train_alphabet.py` finite loss/weight assertions, `frontend/vite.config.ts` `wasmStaticServer` path confinement, `frontend/src/App.tsx` memoization/epsilon gating, `scripts/test_webcam.py` logit/class parity check).

---

### Test Quality Audit

| Test File | Linked Req | Active | Skipped | Circular | Assertion Level | Verdict |
|-----------|------------|--------|---------|----------|-----------------|---------|
| `tests/test_dataset_extraction.py` | ALP-01 | 6 | 0 | 0 | Value (`np.isclose`, `assert_allclose`, class spec) | ✓ VALID |
| `tests/test_alphabet_model.py` | ALP-01 | 3 | 0 | 0 | Value & Behavioral (layer specs, shapes, finite grads) | ✓ VALID |
| `tests/test_onnx_export.py` | ALP-01 | 3 | 0 (3 conditional guards inactive) | 0 | Value (`onnx.checker`, `max_diff < 1e-5` vs PyTorch) | ✓ VALID |
| `frontend/src/workers/__tests__/inference.worker.test.ts` | DEP-01, DEP-02 | 8 | 0 | 0 | Behavioral (INIT->READY, WASM paths, length guard) | ✓ VALID |
| `frontend/src/features/__tests__/alphabetClassifier.test.ts` | ALP-01, ALP-03 | 17 | 0 | 0 | Value & Behavioral (softmax stability, runner-ups, bypass) | ✓ VALID |
| `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` | ALP-03, DEP-02 | 15 | 0 | 0 | Behavioral (busy frame-drop, reset, zero-presence bypass) | ✓ VALID |
| `frontend/src/__tests__/LiveAlphabetCard.test.tsx` | ALP-01, ALP-03 | 9 | 0 | 0 | Value (DOM glyph, theme classes, 3-slot clamp, XSS escape) | ✓ VALID |
| `frontend/src/__tests__/SensitivityControls.test.tsx` | ALP-03, DEP-01 | 8 | 0 | 0 | Value (min/max/step, reset disabled, latency formatting) | ✓ VALID |
| `frontend/src/__tests__/dashboardIntegration.test.tsx` | ALP-01, DEP-02 | 5 | 0 | 0 | Behavioral (column order, default collapsed inspector) | ✓ VALID |
| `frontend/src/__tests__/privacy.test.ts` | DEP-02, DEP-03 | 3 | 0 | 0 | Behavioral (static source regex + runtime egress spies) | ✓ VALID |

**Disabled tests on requirements:** 0 (conditional file-existence `pytest.skip` guards in `tests/test_onnx_export.py` did not trigger; all 3 tests ran and passed).  
**Circular patterns detected:** 0.  
**Insufficient assertions:** 0.

---

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| `frontend/src/hooks/useAlphabetClassifier.ts` | 167–174, 245–248 | `terminate()` clears `isReady` without resetting React `state` | ⚠️ Warning | Non-blocking; if camera is stopped mid-sign, stale bar/runner-ups can remain below `"Camera Standby"` (does not affect live signing or active zero-presence bypass). |
| `scripts/extract_landmarks.py` | 171–204 | No source image hash deduplication before split | ⚠️ Warning | Non-blocking; 278 test rows matched duplicate JPEG files in Kaggle dataset, but deduplicated test evaluation still scores `0.9631` Macro-F1 (>= 0.90). |
| `frontend/src/components/LiveAlphabetCard.tsx`, `frontend/src/App.tsx`, `frontend/index.html` | — | UI-SPEC typography/copywriting deltas & inherited Tailwind CDN script (`02-UI-REVIEW.md`) | ℹ️ Info | Non-blocking; matches `02-03-PLAN.md` Task 1 and passed 5/5 human UAT (`02-UAT.md`). |
| `scripts/test_webcam.py` | 13 | Missing `MPLCONFIGDIR` default before `import mediapipe` | ℹ️ Info | Non-blocking; emits cache fallback warning when `~/.config/matplotlib` is read-only. |

Zero debt markers (`TBD`, `FIXME`, `XXX`), zero stubs, and zero blocking anti-patterns found across all Phase 02 files.

---

## Human Verification Required

All 5 interactive human checks from the initial verification report were executed and passed cleanly in [02-UAT.md](file:///home/rouqh/asl3/.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UAT.md) (`b628279`, 5/5 passed, 0 issues). Subsequent commits (`5aa3b74` security remediations and `7ca7d5e` security sign-off) preserved the exact worker/threshold/rendering behavior verified in UAT. No pending human verification items remain.

| # | Check | Resolution Source | Status |
|---|-------|-------------------|--------|
| 1 | Physical Webcam Static ASL Alphabet Signing | `02-UAT.md` Test 1 (`b628279`) | PASS |
| 2 | Zero-Presence Idle and Rest Hand Transitions | `02-UAT.md` Test 2 (`b628279`) | PASS |
| 3 | Ambiguity and Sub-Threshold Uncertain State | `02-UAT.md` Test 3 (`b628279`) | PASS |
| 4 | Interactive Sensitivity Threshold Slider Adjustment | `02-UAT.md` Test 4 (`b628279`) | PASS |
| 5 | CPU WASM Latency & FPS Performance | `02-UAT.md` Test 5 (`b628279`) | PASS |

---

## Gaps Summary

**No blocking gaps found.** All 12 must-have truths, all 3 ROADMAP Success Criteria, all 4 Phase 02 requirements (`ALP-01`, `ALP-03`, `DEP-01`, `DEP-02`), all 9 CONTEXT decisions (`D-01`–`D-09`), all 5 human UAT scenarios (`02-UAT.md`), and the security sign-off (`02-SECURITY.md`, `threats_open: 0`) are verified against the codebase. Ready to proceed to Phase 03.

---

_Verified: 2026-11-25T13:03:45Z_  
_Verifier: the agent (gsd-verifier)_
