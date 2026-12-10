---
phase: 04-isolated-vocabulary-recognition
verified: 2026-12-10T10:42:00Z
status: human_needed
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
covered_digest: "v4:sha256:b422c29fd5d5296d08ee952f717d580b2a5b329be3218aa0d3b39cefb1f4669a"
behavior_unverified: 0
overrides_applied: 0
human_verification:
  - test: "Live webcam Push-to-Sign recording, mode switching, and gloss classification in browser"
    expected: "Starting the camera, switching to Vocabulary mode via ModeSwitcher (preserving any existing Fingerspelling buffer text), holding Spacebar or Hold to Sign while signing, and releasing classifies the clip via WASM inference.worker.ts, displaying either a WLASL100 gloss with confidence bar + Top-3 runner-ups + LatencyBadge or an Unknown / Other badge with reason."
    why_human: "Requires a physical/virtual webcam stream, live MediaPipe HandLandmarker frames, and real-time browser WASM execution. Additionally, wlasl100_classifier.onnx is currently trained on --bootstrap-synthetic data (D-01) until real dataset/WLASL100/ videos are provided."
  - test: "Out-of-vocabulary / short clip / no-hand Unknown / Other visual feedback and Vocab Sensitivity slider tuning"
    expected: "Tapping Spacebar briefly (< 0.2s), signing without hands in frame, or performing an untrained resting motion renders the amber Unknown / Other badge with the specific human-readable reason from 04-UI-SPEC.md without appending to Recent Glosses; adjusting Vocab Sensitivity (35%–85%) updates the acceptance threshold."
    why_human: "Visual layout, real-time hold timing feel, and live confidence sensitivity behavior require interactive human verification in the browser."
---

# Phase 4: Isolated Vocabulary Recognition Verification Report

**Phase Goal:** User can perform whole-word ASL signs from the WLASL100 vocabulary using Push-to-Sign recording, receiving accurate gloss predictions while out-of-vocabulary motions are rejected as Unknown.
**Verified:** 2026-12-10T10:42:00Z
**Status:** human_needed
**Re-verification:** No — initial verification

## User Flow Coverage (MVP Mode)

Phase Goal (ROADMAP.md `Mode: mvp` / `04-01-PLAN.md` User Story): *As a signer, I want to perform whole-word ASL signs from the WLASL100 vocabulary using Push-to-Sign recording, so that I receive accurate gloss predictions while out-of-vocabulary motions are rejected as Unknown.*

| Step | Expected | Evidence | Status |
| ---- | -------- | -------- | ------ |
| Switch to Vocabulary Mode | User toggles segmented `Recognition Mode` control from `Fingerspelling` (default) to `Vocabulary` while preserving `bufferText` | `frontend/src/components/ModeSwitcher.tsx:27-69`, `frontend/src/App.tsx:398-401`, `frontend/src/__tests__/vocabularyMode.test.tsx` | ✓ |
| Trigger Push-to-Sign Recording | User holds Spacebar or presses-and-holds `Hold to Sign (Space)` button with live `rose-600` recording state and `{N} / 120 frames • {S}s` bar | `frontend/src/hooks/usePushToSign.ts:93-249`, `frontend/src/components/PushToSignButton.tsx:18-128` | ✓ |
| Release & Classify Clip | Releasing resamples clip to `T=32 x 140` (`4480` floats) and dispatches `CLASSIFY_CLIP` to `inference.worker.ts` running `wlasl100_classifier.onnx` | `frontend/src/features/clipResampler.ts:80-90`, `frontend/src/workers/inference.worker.ts:256-320` | ✓ |
| Receive Gloss or Unknown / Other | Accepted signs render uppercase gloss, confidence bar, `LatencyBadge`, Top-3 runner-ups, and recent gloss chip; OOD/short/no-hand clips render `Unknown / Other` + reason | `frontend/src/features/vocabGating.ts:69-126`, `frontend/src/components/VocabularyCard.tsx:16-314` | ✓ |

## Goal Achievement

### Observable Truths

Merged ROADMAP Success Criteria and all `must_haves.truths` from `04-01-PLAN.md`, `04-02-PLAN.md`, and `04-03-PLAN.md`:

| # | Truth | Status | Evidence |
| - | ----- | ------ | -------- |
| 1 | `resample_clip_to_fixed_length` uniformly resamples variable-length `(N, 128) + (N, 8)` clips to fixed `T=32` frames while preserving binary hand presence flags (`63`, `127`) and rejecting non-finite inputs | ✓ VERIFIED | `src/asl/features/clip_resampler.py:12-51`; 9/9 tests pass in `tests/test_clip_resampler.py` (including `python -O`) |
| 2 | `WlaslBiGRU` maps `(B, 32, 140)` trajectory tensors to `(B, 100)` unnormalized logits for the 100-class closed-set WLASL100 vocabulary (`D-02`) | ✓ VERIFIED | `src/asl/models/wlasl_classifier.py:16-64`; verified by `tests/test_wlasl_model.py` |
| 3 | `prepare_wlasl_data.py` supports both real `dataset/WLASL100/` ingestion and `--bootstrap-synthetic` smoke-test generation with signer-independent `GroupShuffleSplit` prior to symmetric mirroring (`D-01`) | ✓ VERIFIED | `scripts/prepare_wlasl_data.py:131-189, 263-332`; verified by `tests/test_wlasl_model.py` |
| 4 | `train_wlasl.py` trains `WlaslBiGRU` with label smoothing (`0.1`) and calibrates MSP + normalized entropy thresholds into `wlasl100_metrics.json` (`D-02`) | ✓ VERIFIED | `scripts/train_wlasl.py:83-251`; verified by `tests/test_wlasl_onnx_export.py` |
| 5 | `export_wlasl_onnx.py` exports `wlasl100_classifier.onnx` (ONNX Opset 17) and `wlasl100_classes.json` to `frontend/public/models/` with `< 1e-5` CPU ONNX Runtime parity across batch sizes 1, 4, and 8 | ✓ VERIFIED | `scripts/export_wlasl_onnx.py:38-92`; `frontend/public/models/wlasl100_classifier.onnx` (2.2M) & `wlasl100_classes.json` (1.1K); `tests/test_wlasl_onnx_export.py` passes |
| 6 | `resampleClip` in `clipResampler.ts` uniformly resamples variable-length `Float32Array[]` frames and anchors to `T=32` with `< 1e-5` parity against Python `clip_resampler.py` while rejecting non-finite inputs | ✓ VERIFIED | `frontend/src/features/clipResampler.ts:23-90`; 4/4 tests pass in `frontend/src/features/__tests__/clipResampler.test.ts` |
| 7 | `vocabGating.ts` enforces `clip_too_short` (`< 6` frames), `insufficient_hands` (`< 6` valid hand frames), `low_confidence` (MSP `< threshold`), and `high_ambiguity` (normalized Shannon entropy `> threshold`) rejections with human-readable reasons (`D-02`, `D-06`, `SGN-03`) | ✓ VERIFIED | `frontend/src/features/vocabGating.ts:10-126`; 3/3 tests pass in `frontend/src/features/__tests__/vocabGating.test.ts` |
| 8 | `inference.worker.ts` handles `INIT_VOCAB` (lazy WASM session creation) and `CLASSIFY_CLIP` (validating `32*140=4480` finite `Float32Array`, running `WlaslBiGRU` ONNX session, returning `VOCAB_RESULT`) without spawning a second worker | ✓ VERIFIED | `frontend/src/workers/inference.worker.ts:228-320`; 22/22 tests pass in `frontend/src/workers/__tests__/inference.worker.test.ts` |
| 9 | `ModeSwitcher` toggles between `Fingerspelling` (default on load) and `Vocabulary` while preserving Fingerspelling `bufferText` intact across mode switches (`D-03`, `D-04`) | ✓ VERIFIED | `frontend/src/components/ModeSwitcher.tsx:27-69`, `frontend/src/App.tsx:398-403`; verified in `frontend/src/__tests__/vocabularyMode.test.tsx` |
| 10 | In `Vocabulary` mode, Spacebar hold or pointer press-and-hold on `PushToSignButton` records `(N, 128) + (N, 8)` frames up to `MAX_CLIP_FRAMES=120`, cancels cleanly on `window.blur` / mode switch / camera stop, and rejects clips `< MIN_CLIP_FRAMES=6` or lacking valid hands without forcing a prediction (`D-04`, `D-05`, `SGN-02`) | ✓ VERIFIED | `frontend/src/hooks/usePushToSign.ts:55-250`, `frontend/src/components/PushToSignButton.tsx:18-128`; 5/5 tests pass in `frontend/src/hooks/__tests__/usePushToSign.test.ts` |
| 11 | `VocabularyCard` displays the top predicted gloss, confidence bar, `LatencyBadge`, Top-3 runner-ups, distinct `Unknown / Other` badge with human-readable reason on OOD/short/low-confidence clips, and recent recognized gloss chips with `Clear Glosses` confirmation (`D-06`, `D-07`, `SGN-03`) | ✓ VERIFIED | `frontend/src/components/VocabularyCard.tsx:16-314`; 9/9 tests pass in `frontend/src/__tests__/vocabularyMode.test.tsx` |
| 12 | `SensitivitySlider` supports Vocabulary confidence thresholding (`0.35–0.85`, default `0.55`) without altering existing Fingerspelling behavior (`D-06`) | ✓ VERIFIED | `frontend/src/components/SensitivitySlider.tsx:10-83`, `frontend/src/App.tsx:468-477`; `SensitivityControls.test.tsx` (8/8) & `vocabularyMode.test.tsx` (9/9) pass |
| 13 | All new Phase 4 frontend modules pass zero-streaming privacy audits in `privacy.test.ts` (`DEP-03`) | ✓ VERIFIED | `frontend/src/__tests__/privacy.test.ts:67-76`; 3/3 tests pass |

**Score:** 13/13 truths verified (0 behavior_unverified; live browser webcam UAT items routed to Human Verification Required)

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `src/asl/features/clip_resampler.py` | Uniform `T=32` nearest-frame clip resampler | ✓ VERIFIED | 51 lines; exports `WLASL_SEQUENCE_LENGTH`, `resample_clip_to_fixed_length` |
| `src/asl/models/wlasl_classifier.py` | `WlaslBiGRU` bidirectional GRU with attention pooling | ✓ VERIFIED | 64 lines; exports `WLASL_SEQUENCE_LENGTH`, `WLASL_INPUT_DIM`, `WLASL_NUM_CLASSES`, `WlaslBiGRU` |
| `scripts/extract_wlasl_landmarks.py` | Offline WLASL100 MP4 landmark extractor | ✓ VERIFIED | 274 lines; MediaPipe `HandLandmarker` multiprocessing |
| `scripts/prepare_wlasl_data.py` | Signer-independent WLASL100 data prep & `--bootstrap-synthetic` | ✓ VERIFIED | 358 lines; `GroupShuffleSplit` prior to `mirror_sequence` |
| `scripts/train_wlasl.py` | `WlaslBiGRU` training & OOD MSP/entropy calibration | ✓ VERIFIED | 301 lines; `label_smoothing=0.1` + `calibrate_ood_thresholds` |
| `scripts/export_wlasl_onnx.py` | ONNX Opset 17 exporter & CPU ORT parity verifier | ✓ VERIFIED | 169 lines; exports Opset 17 & verifies `< 1e-5` parity |
| `frontend/public/models/wlasl100_classifier.onnx` | Exported 100-class WLASL100 ONNX model | ✓ VERIFIED | 2.2 MB ONNX binary present & tested by `test_wlasl_onnx_export.py` |
| `frontend/public/models/wlasl100_classes.json` | Ordered 100-gloss WLASL100 class list | ✓ VERIFIED | 1.1 KB JSON present & tested by `test_wlasl_onnx_export.py` |
| `frontend/src/types/inference.ts` | Vocabulary worker messages, constants, `VocabClassificationResult` | ✓ VERIFIED | 155 lines; all required types & constants exported |
| `frontend/src/features/clipResampler.ts` | Deterministic `T=32` clip resampling matching Python | ✓ VERIFIED | 90 lines; exports `resampleClip`, `prepareClipTrajectory` |
| `frontend/src/features/vocabGating.ts` | Normalized Shannon entropy & dual-gate `Unknown / Other` | ✓ VERIFIED | 126 lines; exports `computeNormalizedEntropy`, `evaluateVocabPrediction`, `VOCAB_REJECTION_MESSAGES` |
| `frontend/src/workers/inference.worker.ts` | Extended WASM worker handling `INIT_VOCAB` and `CLASSIFY_CLIP` | ✓ VERIFIED | 524 lines; lazy `vocabSession` + `4480`-float validation + `evaluateVocabPrediction` |
| `frontend/src/hooks/usePushToSign.ts` | Hold-to-Sign state machine & lifecycle | ✓ VERIFIED | 250 lines; exports `PushToSignStatus`, `UsePushToSignOptions`, `UsePushToSignReturn`, `usePushToSign` |
| `frontend/src/components/ModeSwitcher.tsx` | Segmented `Fingerspelling` \| `Vocabulary` toggle | ✓ VERIFIED | 69 lines; exports `ModeSwitcher` |
| `frontend/src/components/PushToSignButton.tsx` | Hold-to-Sign tactile button with duration progress bar | ✓ VERIFIED | 128 lines; exports `PushToSignButton` |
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
| `VocabularyCard.tsx` | `result` (`VocabClassificationResult`) | `usePushToSign` → `prepareClipTrajectory` → `inference.worker.ts` (`CLASSIFY_CLIP` on `wlasl100_classifier.onnx`) → `evaluateVocabPrediction` | Yes (real ONNX WASM tensor evaluation + OOD gating) | ✓ FLOWING |
| `PushToSignButton.tsx` | `frameCount`, `status` | `usePushToSign` buffering live `normalizedTensor` + `handAnchors` per frame | Yes (live frame accumulation capped at `MAX_CLIP_FRAMES=120`) | ✓ FLOWING |

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
| -------- | ------- | ------ | ------ |
| Python clip resampler, `WlaslBiGRU`, dataset prep, and ONNX Opset 17 export/parity | `/home/rouqh/asl3/.venv/bin/pytest tests/test_clip_resampler.py tests/test_wlasl_model.py tests/test_wlasl_onnx_export.py -v` | `18 passed in 7.39s` | ✓ PASS |
| Full frontend Vitest suite (20 files including `clipResampler`, `vocabGating`, `inference.worker`, `usePushToSign`, `vocabularyMode`, `privacy`) | `npm --prefix /home/rouqh/asl3/frontend test -- --run` | `20 passed (20), 207 passed (207)` | ✓ PASS |
| TypeScript type-check across frontend | `npx --prefix /home/rouqh/asl3/frontend tsc -p /home/rouqh/asl3/frontend/tsconfig.json --noEmit` | Exit 0, 0 errors | ✓ PASS |

### Requirements Coverage

Cross-referenced against `.planning/REQUIREMENTS.md`:

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| **SGN-01** | `04-01`, `04-02`, `04-03` | System classifies isolated ASL vocabulary signs from bounded temporal landmark clips across the WLASL100 core vocabulary subset | ✓ SATISFIED | `WlaslBiGRU` (`wlasl100_classifier.onnx` + `wlasl100_classes.json`), `clipResampler.ts`, `inference.worker.ts` `CLASSIFY_CLIP`, `VocabularyCard.tsx` |
| **SGN-02** | `04-03` | User can explicitly trigger sign recording boundaries using a Push-to-Sign control (spacebar hold or UI button) with visual recording state feedback | ✓ SATISFIED | `usePushToSign.ts`, `PushToSignButton.tsx`, `ModeSwitcher.tsx`, `App.tsx`, `usePushToSign.test.ts` (5/5) |
| **SGN-03** | `04-02`, `04-03` | System explicitly rejects out-of-vocabulary or low-confidence gestures with an Unknown/Other status rather than forcing a false positive match | ✓ SATISFIED | `vocabGating.ts` (4-gate MSP + normalized Shannon entropy), `usePushToSign.ts` local short/no-hand gates, `VocabularyCard.tsx` `Unknown / Other` badge + reason |
| **DEP-03** | `04-03` | System enforces zero video streaming: raw camera frames never leave local browser memory and are garbage collected immediately | ✓ SATISFIED | `privacy.test.ts` expanded to audit all 6 new Phase 4 frontend modules (`3/3` passed) |

No orphaned requirements found for Phase 4 in `REQUIREMENTS.md`.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
| ---- | ---- | ------- | -------- | ------ |
| — | — | None found (`TBD`/`FIXME`/`XXX`/`TODO`/`HACK`/stub scan returned 0 matches across all 18 Phase 4 files) | — | None |

### Human Verification Required

1. **Live webcam Push-to-Sign recording, mode switching, and gloss classification in browser**
   - **Test:** Launch the frontend (`npm run dev`), start the camera feed, spell a few letters in `Fingerspelling` mode, switch to `Vocabulary` mode via `ModeSwitcher`, hold `Spacebar` or press-and-hold `Hold to Sign (Space)` while signing, then release (and switch back to `Fingerspelling` to verify the spelled buffer remained intact).
   - **Expected:** `PushToSignButton` transitions to `rose-600` recording state with live `{N} / 120 frames • {S}s` progress bar; releasing dispatches `CLASSIFY_CLIP` to `inference.worker.ts` and `VocabularyCard` renders either an uppercase WLASL100 gloss with confidence bar, `LatencyBadge`, Top-3 runner-ups, and a recent gloss chip, or `Unknown / Other`. Note: `wlasl100_classifier.onnx` currently uses `--bootstrap-synthetic` weights (`D-01`) until real `dataset/WLASL100/` videos are trained.
   - **Why human:** Requires a live webcam stream, real-time MediaPipe `HandLandmarker`, and browser WASM execution.

2. **Out-of-vocabulary / short clip / no-hand `Unknown / Other` feedback and `Vocab Sensitivity` slider**
   - **Test:** In `Vocabulary` mode, tap `Spacebar` briefly (`< 0.2s`), hold `Spacebar` with no hands visible, and hold `Spacebar` while performing an untrained resting/random motion; adjust `Vocab Sensitivity` between `35%` and `85%`.
   - **Expected:** Amber `Unknown / Other` badge appears with the exact `04-UI-SPEC.md` human-readable reason (`clip_too_short`, `insufficient_hands`, `low_confidence`, or `high_ambiguity`) without appending to `Recent Glosses`.
   - **Why human:** Visual layout, hold-duration UX feel, and live OOD sensitivity behavior require interactive human verification.

### Gaps Summary

No automated implementation gaps or blockers were found. All 13 must-have truths, 17 artifacts, 9 key links, 4 requirements (`SGN-01`, `SGN-02`, `SGN-03`, `DEP-03`), 18 Phase 4 Python tests, 207 frontend Vitest tests, and `tsc --noEmit` checks pass. Status is `human_needed` pending interactive browser/webcam UAT.

---

_Verified: 2026-12-10T10:42:00Z_
_Verifier: the agent (gsd-verifier)_
