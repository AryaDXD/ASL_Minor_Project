---
phase: 04-isolated-vocabulary-recognition
verified: 2026-12-10T20:42:00Z
status: passed
score: 13/13 must-haves verified
covered_files:
  - ".planning/phases/04-isolated-vocabulary-recognition/04-01-PLAN.md"
  - ".planning/phases/04-isolated-vocabulary-recognition/04-01-SUMMARY.md"
  - ".planning/phases/04-isolated-vocabulary-recognition/04-02-PLAN.md"
  - ".planning/phases/04-isolated-vocabulary-recognition/04-02-SUMMARY.md"
  - ".planning/phases/04-isolated-vocabulary-recognition/04-03-PLAN.md"
  - ".planning/phases/04-isolated-vocabulary-recognition/04-03-SUMMARY.md"
  - "frontend/public/models/wlasl100_classes.json"
  - "frontend/public/models/wlasl100_classifier.onnx"
  - "frontend/src/App.tsx"
  - "frontend/src/__tests__/privacy.test.ts"
  - "frontend/src/__tests__/vocabularyMode.test.tsx"
  - "frontend/src/components/ModeSwitcher.tsx"
  - "frontend/src/components/PushToSignButton.tsx"
  - "frontend/src/components/SensitivitySlider.tsx"
  - "frontend/src/components/VocabularyCard.tsx"
  - "frontend/src/features/__tests__/clipResampler.test.ts"
  - "frontend/src/features/__tests__/vocabGating.test.ts"
  - "frontend/src/features/clipResampler.ts"
  - "frontend/src/features/vocabGating.ts"
  - "frontend/src/hooks/__tests__/usePushToSign.test.ts"
  - "frontend/src/hooks/useAlphabetClassifier.ts"
  - "frontend/src/hooks/useFingerspellingBuffer.ts"
  - "frontend/src/hooks/usePushToSign.ts"
  - "frontend/src/types/inference.ts"
  - "frontend/src/workers/__tests__/inference.worker.test.ts"
  - "frontend/src/workers/inference.worker.ts"
  - "scripts/export_wlasl_onnx.py"
  - "scripts/extract_wlasl_landmarks.py"
  - "scripts/prepare_wlasl_data.py"
  - "scripts/train_wlasl.py"
  - "src/asl/features/__init__.py"
  - "src/asl/features/clip_resampler.py"
  - "src/asl/models/__init__.py"
  - "src/asl/models/wlasl_classifier.py"
  - "tests/test_clip_resampler.py"
  - "tests/test_wlasl_model.py"
  - "tests/test_wlasl_onnx_export.py"
covered_digest: "v4:sha256:ca8414e80cf75e025c733ee44df83556c331f5df579e25b86bbc401d5828756b"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: human_needed
  previous_score: 13/13 must-haves verified
  gaps_closed:
    - "Interactive browser/webcam UAT completed in 04-UAT.md (2/2 passed)"
    - "Real WLASL100 ONNX model trained and exported from dataset/WSASL100 (commit e97dc1b)"
    - "Spacebar Push-to-Sign allowed when a UI button has focus (commit 2a29bf6)"
  gaps_remaining: []
  regressions: []
---

# Phase 4: Isolated Vocabulary Recognition Verification Report

**Phase Goal:** User can perform whole-word ASL signs from the WLASL100 vocabulary using Push-to-Sign recording, receiving accurate gloss predictions while out-of-vocabulary motions are rejected as Unknown.
**Verified:** 2026-12-10T20:42:00Z
**Status:** passed
**Re-verification:** Yes — after `04-UAT.md` completion (2/2 passed) and commits `e97dc1b`, `2a29bf6`

## User Flow Coverage (MVP Mode)

Phase Goal (ROADMAP.md `Mode: mvp` / `04-01-PLAN.md` User Story): *As a signer, I want to perform whole-word ASL signs from the WLASL100 vocabulary using Push-to-Sign recording, so that I receive accurate gloss predictions while out-of-vocabulary motions are rejected as Unknown.*

| Step | Expected | Evidence | Status |
| ---- | -------- | -------- | ------ |
| Switch to Vocabulary Mode | User toggles segmented `Recognition Mode` control from `Fingerspelling` (default) to `Vocabulary` while preserving `bufferText` | `frontend/src/components/ModeSwitcher.tsx:27-69`, `frontend/src/App.tsx:398-401`, `frontend/src/__tests__/vocabularyMode.test.tsx`, `04-UAT.md` Test 1 (`pass`) | ✓ |
| Trigger Push-to-Sign Recording | User holds Spacebar (even when a UI button has focus) or presses-and-holds `Hold to Sign (Space)` button with live `rose-600` recording state and `{N} / 120 frames • {S}s` bar | `frontend/src/hooks/usePushToSign.ts`, `frontend/src/components/PushToSignButton.tsx` (focus fix in `2a29bf6`), `04-UAT.md` Test 1 (`pass`) | ✓ |
| Release & Classify Clip | Releasing resamples clip to `T=32 x 140` (`4480` floats) and dispatches `CLASSIFY_CLIP` to `inference.worker.ts` running `wlasl100_classifier.onnx` | `frontend/src/features/clipResampler.ts:80-90`, `frontend/src/workers/inference.worker.ts:256-320`, `e97dc1b`, `04-UAT.md` Test 1 (`pass`) | ✓ |
| Receive Gloss or Unknown / Other | Accepted signs render uppercase gloss, confidence bar, `LatencyBadge`, Top-3 runner-ups, and recent gloss chip; OOD/short/no-hand clips render `Unknown / Other` + reason | `frontend/src/features/vocabGating.ts:69-126`, `frontend/src/components/VocabularyCard.tsx:16-314`, `04-UAT.md` Tests 1–2 (`pass`) | ✓ |

## Goal Achievement

### Observable Truths

Merged ROADMAP Success Criteria and all `must_haves.truths` from `04-01-PLAN.md`, `04-02-PLAN.md`, and `04-03-PLAN.md`:

| # | Truth | Status | Evidence |
| - | ----- | ------ | -------- |
| 1 | `resample_clip_to_fixed_length` uniformly resamples variable-length `(N, 128) + (N, 8)` clips to fixed `T=32` frames while preserving binary hand presence flags (`63`, `127`) and rejecting non-finite inputs | ✓ VERIFIED | `src/asl/features/clip_resampler.py:12-51`; 9/9 tests pass in `tests/test_clip_resampler.py` (including `python -O`) |
| 2 | `WlaslBiGRU` maps `(B, 32, 140)` trajectory tensors to `(B, 100)` unnormalized logits for the 100-class closed-set WLASL100 vocabulary (`D-02`) | ✓ VERIFIED | `src/asl/models/wlasl_classifier.py:16-64`; verified by `tests/test_wlasl_model.py` |
| 3 | `prepare_wlasl_data.py` supports both real `dataset/WLASL100/` ingestion and `--bootstrap-synthetic` smoke-test generation with signer-independent `GroupShuffleSplit` prior to symmetric mirroring (`D-01`) | ✓ VERIFIED | `scripts/prepare_wlasl_data.py:131-189, 263-332`; verified by `tests/test_wlasl_model.py` |
| 4 | `train_wlasl.py` trains `WlaslBiGRU` with label smoothing (`0.1`) and calibrates MSP + normalized entropy thresholds into `wlasl100_metrics.json` (`D-02`) | ✓ VERIFIED | `scripts/train_wlasl.py:83-251`; verified by `tests/test_wlasl_onnx_export.py` |
| 5 | `export_wlasl_onnx.py` exports `wlasl100_classifier.onnx` (ONNX Opset 17) and `wlasl100_classes.json` to `frontend/public/models/` with `< 1e-5` CPU ONNX Runtime parity across batch sizes 1, 4, and 8 | ✓ VERIFIED | `scripts/export_wlasl_onnx.py:38-92`; real WLASL100 weights exported in `e97dc1b` (`frontend/public/models/wlasl100_classifier.onnx` 2.2M & `wlasl100_classes.json` 1.1K); `tests/test_wlasl_onnx_export.py` passes |
| 6 | `resampleClip` in `clipResampler.ts` uniformly resamples variable-length `Float32Array[]` frames and anchors to `T=32` with `< 1e-5` parity against Python `clip_resampler.py` while rejecting non-finite inputs | ✓ VERIFIED | `frontend/src/features/clipResampler.ts:23-90`; 4/4 tests pass in `frontend/src/features/__tests__/clipResampler.test.ts` |
| 7 | `vocabGating.ts` enforces `clip_too_short` (`< 6` frames), `insufficient_hands` (`< 6` valid hand frames), `low_confidence` (MSP `< threshold`), and `high_ambiguity` (normalized Shannon entropy `> threshold`) rejections with human-readable reasons (`D-02`, `D-06`, `SGN-03`) | ✓ VERIFIED | `frontend/src/features/vocabGating.ts:10-126`; 3/3 tests pass in `frontend/src/features/__tests__/vocabGating.test.ts` |
| 8 | `inference.worker.ts` handles `INIT_VOCAB` (lazy WASM session creation) and `CLASSIFY_CLIP` (validating `32*140=4480` finite `Float32Array`, running `WlaslBiGRU` ONNX session, returning `VOCAB_RESULT`) without spawning a second worker | ✓ VERIFIED | `frontend/src/workers/inference.worker.ts:228-320`; 22/22 tests pass in `frontend/src/workers/__tests__/inference.worker.test.ts` |
| 9 | `ModeSwitcher` toggles between `Fingerspelling` (default on load) and `Vocabulary` while preserving Fingerspelling `bufferText` intact across mode switches (`D-03`, `D-04`) | ✓ VERIFIED | `frontend/src/components/ModeSwitcher.tsx:27-69`, `frontend/src/App.tsx:398-403`; `frontend/src/__tests__/vocabularyMode.test.tsx`; `04-UAT.md` Test 1 (`pass`) |
| 10 | In `Vocabulary` mode, Spacebar hold (even when a button has focus) or pointer press-and-hold on `PushToSignButton` records `(N, 128) + (N, 8)` frames up to `MAX_CLIP_FRAMES=120`, cancels cleanly on `window.blur` / mode switch / camera stop, and rejects clips `< MIN_CLIP_FRAMES=6` or lacking valid hands without forcing a prediction (`D-04`, `D-05`, `SGN-02`) | ✓ VERIFIED | `frontend/src/hooks/usePushToSign.ts`, `frontend/src/components/PushToSignButton.tsx` (`2a29bf6`); 5/5 tests pass in `frontend/src/hooks/__tests__/usePushToSign.test.ts`; `04-UAT.md` Tests 1–2 (`pass`) |
| 11 | `VocabularyCard` displays the top predicted gloss, confidence bar, `LatencyBadge`, Top-3 runner-ups, distinct `Unknown / Other` badge with human-readable reason on OOD/short/low-confidence clips, and recent recognized gloss chips with `Clear Glosses` confirmation (`D-06`, `D-07`, `SGN-03`) | ✓ VERIFIED | `frontend/src/components/VocabularyCard.tsx:16-314`; 9/9 tests pass in `frontend/src/__tests__/vocabularyMode.test.tsx`; `04-UAT.md` Tests 1–2 (`pass`) |
| 12 | `SensitivitySlider` supports Vocabulary confidence thresholding (`0.35–0.85`, default `0.55`) without altering existing Fingerspelling behavior (`D-06`) | ✓ VERIFIED | `frontend/src/components/SensitivitySlider.tsx:10-83`, `frontend/src/App.tsx:468-477`; `SensitivityControls.test.tsx` (8/8) & `vocabularyMode.test.tsx` (9/9) pass; `04-UAT.md` Test 2 (`pass`) |
| 13 | All new Phase 4 frontend modules pass zero-streaming privacy audits in `privacy.test.ts` (`DEP-03`) | ✓ VERIFIED | `frontend/src/__tests__/privacy.test.ts:67-76`; 3/3 tests pass |

**Score:** 13/13 truths verified (0 behavior_unverified; `04-UAT.md` 2/2 passed)

### Advisory (New Scope, Unevidenced)

None

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `src/asl/features/clip_resampler.py` | Uniform `T=32` nearest-frame clip resampler | ✓ VERIFIED | 51 lines; exports `WLASL_SEQUENCE_LENGTH`, `resample_clip_to_fixed_length` |
| `src/asl/models/wlasl_classifier.py` | `WlaslBiGRU` bidirectional GRU with attention pooling | ✓ VERIFIED | 64 lines; exports `WLASL_SEQUENCE_LENGTH`, `WLASL_INPUT_DIM`, `WLASL_NUM_CLASSES`, `WlaslBiGRU` |
| `scripts/extract_wlasl_landmarks.py` | Offline WLASL100 MP4 landmark extractor | ✓ VERIFIED | 274 lines; MediaPipe `HandLandmarker` multiprocessing |
| `scripts/prepare_wlasl_data.py` | Signer-independent WLASL100 data prep & `--bootstrap-synthetic` | ✓ VERIFIED | 358 lines; `GroupShuffleSplit` prior to `mirror_sequence` |
| `scripts/train_wlasl.py` | `WlaslBiGRU` training & OOD MSP/entropy calibration | ✓ VERIFIED | 301 lines; `label_smoothing=0.1` + `calibrate_ood_thresholds` |
| `scripts/export_wlasl_onnx.py` | ONNX Opset 17 exporter & CPU ORT parity verifier | ✓ VERIFIED | 169 lines; exports Opset 17 & verifies `< 1e-5` parity |
| `frontend/public/models/wlasl100_classifier.onnx` | Exported 100-class WLASL100 ONNX model | ✓ VERIFIED | 2.2 MB real WLASL100 ONNX binary (`e97dc1b`) tested by `test_wlasl_onnx_export.py` |
| `frontend/public/models/wlasl100_classes.json` | Ordered 100-gloss WLASL100 class list | ✓ VERIFIED | 1.1 KB JSON (`e97dc1b`) tested by `test_wlasl_onnx_export.py` |
| `frontend/src/types/inference.ts` | Vocabulary worker messages, constants, `VocabClassificationResult` | ✓ VERIFIED | 155 lines; all required types & constants exported |
| `frontend/src/features/clipResampler.ts` | Deterministic `T=32` clip resampling matching Python | ✓ VERIFIED | 90 lines; exports `resampleClip`, `prepareClipTrajectory` |
| `frontend/src/features/vocabGating.ts` | Normalized Shannon entropy & dual-gate `Unknown / Other` | ✓ VERIFIED | 126 lines; exports `computeNormalizedEntropy`, `evaluateVocabPrediction`, `VOCAB_REJECTION_MESSAGES` |
| `frontend/src/workers/inference.worker.ts` | Extended WASM worker handling `INIT_VOCAB` and `CLASSIFY_CLIP` | ✓ VERIFIED | 524 lines; lazy `vocabSession` + `4480`-float validation + `evaluateVocabPrediction` |
| `frontend/src/hooks/usePushToSign.ts` | Hold-to-Sign state machine & lifecycle | ✓ VERIFIED | 250 lines; `FOCUS_GUARDED_TAGS` updated in `2a29bf6` so Spacebar works when a button has focus |
| `frontend/src/components/ModeSwitcher.tsx` | Segmented `Fingerspelling` \| `Vocabulary` toggle | ✓ VERIFIED | 69 lines; exports `ModeSwitcher` |
| `frontend/src/components/PushToSignButton.tsx` | Hold-to-Sign tactile button with duration progress bar | ✓ VERIFIED | `pointerHeldRef` guard added in `2a29bf6` so Spacebar + pointer release never conflict |
| `frontend/src/components/VocabularyCard.tsx` | Gloss stage, `Unknown / Other` badge, Top-3, `LatencyBadge`, recent chips | ✓ VERIFIED | 314 lines; exports `VocabularyCard` |
| `frontend/src/App.tsx` | Unified Fingerspelling + Vocabulary workspace integration | ✓ VERIFIED | 628 lines; wires `ModeSwitcher`, `usePushToSign`, `PushToSignButton`, `VocabularyCard`, `SensitivitySlider` |

### Key Link Verification

| From | To | Via | Status | Details |
| ---- | -- | --- | ------ | ------- |
| `src/asl/features/clip_resampler.py` | `src/asl/features/trajectory.py` | `build_trajectory_tensor(resampled_frames, resampled_anchors)` | ✓ WIRED | Verified in `scripts/prepare_wlasl_data.py:178-179` & `tests/test_clip_resampler.py` |
| `scripts/prepare_wlasl_data.py` | `src/asl/features/clip_resampler.py` | `resample_clip_to_fixed_length` | ✓ WIRED | Imported at `scripts/prepare_wlasl_data.py:24`, called at lines `178`, `263` |
| `scripts/train_wlasl.py` | `src/asl/models/wlasl_classifier.py` | `WlaslBiGRU` | ✓ WIRED | Imported at `scripts/train_wlasl.py:32`, instantiated at line `186` |
| `scripts/export_wlasl_onnx.py` | `frontend/public/models/wlasl100_classifier.onnx` | `torch.onnx.export` `opset_version=17` + CPU ORT parity check | ✓ WIRED | `scripts/export_wlasl_onnx.py:38, 92` |
| `frontend/src/features/clipResampler.ts` | `frontend/src/features/trajectory.ts` | `buildTrajectoryTensor(resampledFrames, resampledAnchors)` | ✓ WIRED | Imported at `clipResampler.ts:3`, called at line `89` |
| `frontend/src/workers/inference.worker.ts` | `frontend/src/features/vocabGating.ts` | `evaluateVocabPrediction` | ✓ WIRED | Imported at `inference.worker.ts:13`, called at line `302` |
| `frontend/src/hooks/usePushToSign.ts` | `frontend/src/features/clipResampler.ts` | `prepareClipTrajectory` | ✓ WIRED | Imported at `usePushToSign.ts:2`, called at line `139` |
| `frontend/src/hooks/usePushToSign.ts` | `frontend/src/hooks/useAlphabetClassifier.ts` | shared `inference.worker.ts` `classifyClip` | ✓ WIRED | `classifyClip` passed via `UsePushToSignOptions` in `App.tsx:158` |
| `frontend/src/App.tsx` | `frontend/src/components/ModeSwitcher.tsx` | `recognitionMode` state controlling Spacebar and UI stack | ✓ WIRED | `App.tsx:398-479` |

### Data-Flow Trace (Level 4)

| Artifact | Data Variable | Source | Produces Real Data | Status |
| -------- | ------------- | ------ | ------------------ | ------ |
| `VocabularyCard.tsx` | `result` (`VocabClassificationResult`) | `usePushToSign` → `prepareClipTrajectory` → `inference.worker.ts` (`CLASSIFY_CLIP` on `wlasl100_classifier.onnx`) → `evaluateVocabPrediction` | Yes (real WLASL100 ONNX WASM tensor evaluation + OOD gating) | ✓ FLOWING |
| `PushToSignButton.tsx` | `frameCount`, `status` | `usePushToSign` buffering live `normalizedTensor` + `handAnchors` per frame | Yes (live frame accumulation capped at `MAX_CLIP_FRAMES=120`) | ✓ FLOWING |

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
| -------- | ------- | ------ | ------ |
| Python clip resampler, `WlaslBiGRU`, dataset prep, and ONNX Opset 17 export/parity | `/home/rouqh/asl3/.venv/bin/pytest tests/test_clip_resampler.py tests/test_wlasl_model.py tests/test_wlasl_onnx_export.py -v` | `18 passed in 10.34s` | ✓ PASS |
| Full frontend Vitest suite (20 files including `clipResampler`, `vocabGating`, `inference.worker`, `usePushToSign`, `vocabularyMode`, `privacy`) | `npm --prefix /home/rouqh/asl3/frontend test -- --run` | `20 passed (20), 207 passed (207)` | ✓ PASS |
| TypeScript type-check across frontend | `npx --prefix /home/rouqh/asl3/frontend tsc -p /home/rouqh/asl3/frontend/tsconfig.json --noEmit` | Exit 0, 0 errors | ✓ PASS |
| Interactive browser/webcam UAT (`04-UAT.md`) | Live browser verification of Spacebar/button Push-to-Sign, mode switching, buffer preservation, real WLASL100 ONNX classification, and `Unknown / Other` rejection | `2/2 passed` (`status: complete`) | ✓ PASS |

### Requirements Coverage

Cross-referenced against `.planning/REQUIREMENTS.md`:

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| **SGN-01** | `04-01`, `04-02`, `04-03` | System classifies isolated ASL vocabulary signs from bounded temporal landmark clips across the WLASL100 core vocabulary subset | ✓ SATISFIED | `WlaslBiGRU` (`wlasl100_classifier.onnx` + `wlasl100_classes.json` from `e97dc1b`), `clipResampler.ts`, `inference.worker.ts` `CLASSIFY_CLIP`, `VocabularyCard.tsx`, `04-UAT.md` Test 1 |
| **SGN-02** | `04-03` | User can explicitly trigger sign recording boundaries using a Push-to-Sign control (spacebar hold or UI button) with visual recording state feedback | ✓ SATISFIED | `usePushToSign.ts`, `PushToSignButton.tsx` (`2a29bf6`), `ModeSwitcher.tsx`, `App.tsx`, `usePushToSign.test.ts` (5/5), `04-UAT.md` Test 1 |
| **SGN-03** | `04-02`, `04-03` | System explicitly rejects out-of-vocabulary or low-confidence gestures with an Unknown/Other status rather than forcing a false positive match | ✓ SATISFIED | `vocabGating.ts` (4-gate MSP + normalized Shannon entropy), `usePushToSign.ts` local short/no-hand gates, `VocabularyCard.tsx` `Unknown / Other` badge + reason, `04-UAT.md` Test 2 |
| **DEP-03** | `04-03` | System enforces zero video streaming: raw camera frames never leave local browser memory and are garbage collected immediately | ✓ SATISFIED | `privacy.test.ts` expanded to audit all 6 new Phase 4 frontend modules (`3/3` passed) |

No orphaned requirements found for Phase 4 in `REQUIREMENTS.md`.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
| ---- | ---- | ------- | -------- | ------ |
| — | — | None found | — | None |

### Human Verification Required

None — interactive browser/webcam UAT completed in `04-UAT.md` (`2/2 passed`).

### Gaps Summary

No gaps remain. All 13 must-have truths, 17 artifacts, 9 key links, 4 requirements (`SGN-01`, `SGN-02`, `SGN-03`, `DEP-03`), 18 Phase 4 Python tests, 207 frontend Vitest tests, `tsc --noEmit`, and 2/2 interactive browser UAT checks (`04-UAT.md`) pass.

---

_Verified: 2026-12-10T20:42:00Z_
_Verifier: the agent (gsd-verifier)_
