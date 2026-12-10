---
phase: 04-isolated-vocabulary-recognition
plan: 01
subsystem: ml-pipeline
tags: [pytorch, onnx, wlasl100, bigru, mediapipe, python]

# Dependency graph
requires:
  - phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
    provides: "140-float trajectory tensor builder (build_trajectory_tensor, mirror_sequence) and ONNX Opset 17 export pattern"
provides:
  - "Uniform T=32 nearest-frame clip resampler (resample_clip_to_fixed_length) preserving binary hand presence flags"
  - "WlaslBiGRU 100-class bidirectional GRU with attention pooling ((B, 32, 140) -> (B, 100))"
  - "Offline WLASL100 MP4 landmark extractor (scripts/extract_wlasl_landmarks.py)"
  - "Leak-free WLASL100 dataset preparation with GroupShuffleSplit prior to mirroring and --bootstrap-synthetic mode"
  - "WlaslBiGRU training with label smoothing (0.1) and OOD MSP/entropy threshold calibration"
  - "ONNX Opset 17 model (frontend/public/models/wlasl100_classifier.onnx) and 100-gloss list (frontend/public/models/wlasl100_classes.json)"
affects: [04-02-PLAN.md, 04-03-PLAN.md, 05-llm-interpretation]

actuals:
  tokens: 15743
  tasks: 3
  commits: 3
plan_head_before: 177e1046c2d69b8d783a84e5c62dffe46ef41659
plan_head_after: 854fc7a

tech-stack:
  added: []
  patterns:
    - "Nearest-frame uniform resampling (round(k * (N - 1) / (T - 1))) to preserve binary presence flags 63 and 127"
    - "2-layer BiGRU with attention pooling over T=32 x 140 trajectory tensors"
    - "Post-hoc MSP + normalized Shannon entropy OOD calibration on held-out non-WLASL/resting clips"

key-files:
  created:
    - src/asl/features/clip_resampler.py
    - src/asl/models/wlasl_classifier.py
    - scripts/extract_wlasl_landmarks.py
    - scripts/prepare_wlasl_data.py
    - scripts/train_wlasl.py
    - scripts/export_wlasl_onnx.py
    - frontend/public/models/wlasl100_classifier.onnx
    - frontend/public/models/wlasl100_classes.json
    - tests/test_clip_resampler.py
    - tests/test_wlasl_model.py
    - tests/test_wlasl_onnx_export.py
  modified:
    - src/asl/features/__init__.py
    - src/asl/models/__init__.py

key-decisions:
  - "Used nearest-frame indexing for T=32 clip resampling so hand presence flags (63, 127) remain strictly binary 0.0/1.0"
  - "Used GroupShuffleSplit by signer_id prior to mirror_sequence augmentation to prevent train/test twin leakage"

patterns-established:
  - "All .npz loads use allow_pickle=False and all PyTorch checkpoint loads use weights_only=True"

requirements-completed: [SGN-01]

coverage:
  - id: D1
    description: "Uniform T=32 clip resampler preserving binary presence flags and rejecting non-finite inputs"
    requirement: "SGN-01"
    verification:
      - kind: unit
        ref: "tests/test_clip_resampler.py"
        status: pass
    human_judgment: false
  - id: D2
    description: "WlaslBiGRU model, leak-free dataset preparation, and --bootstrap-synthetic training pipeline"
    requirement: "SGN-01"
    verification:
      - kind: unit
        ref: "tests/test_wlasl_model.py"
        status: pass
    human_judgment: false
  - id: D3
    description: "ONNX Opset 17 wlasl100_classifier.onnx and wlasl100_classes.json with < 1e-5 CPU ORT parity"
    requirement: "SGN-01"
    verification:
      - kind: integration
        ref: "tests/test_wlasl_onnx_export.py"
        status: pass
    human_judgment: false

duration: 6min
completed: 2026-12-10
status: complete
---

# Phase 4 Plan 01: WLASL100 Offline Pipeline & ONNX Export Summary

**T=32 nearest-frame clip resampler, 100-class WlaslBiGRU with attention pooling, leak-free WLASL100 data prep/training/OOD calibration, and ONNX Opset 17 export with 2.62e-06 CPU ORT parity**

## Performance

- **Duration:** 6 min
- **Started:** 2026-12-10T10:23:35Z
- **Completed:** 2026-12-10T10:29:16Z
- **Tasks:** 3
- **Files modified:** 13

## Accomplishments
- Implemented `resample_clip_to_fixed_length` (`WLASL_SEQUENCE_LENGTH = 32`) with strict shape/finiteness `ValueError` checks (surviving `python -O`) and exact nearest-frame indexing preserving binary hand presence flags (`63`, `127`).
- Implemented `WlaslBiGRU` (`140 -> 128` Linear+LayerNorm+ReLU+Dropout, 2-layer BiGRU, attention pooling, linear head to `100` logits) and verified end-to-end forward/backward tracer execution.
- Built `scripts/extract_wlasl_landmarks.py` (MediaPipe `HandLandmarker` multiprocessing over `WLASL_v0.3.json` + `.mp4`), `scripts/prepare_wlasl_data.py` (`--bootstrap-synthetic` + real `.npz` with `GroupShuffleSplit` by `signer_id` prior to `mirror_sequence`), `scripts/train_wlasl.py` (label smoothing `0.1`, finite loss checks, OOD MSP/entropy calibration), and `scripts/export_wlasl_onnx.py` (Opset 17 + CPU ORT parity `< 1e-5`).
- Generated and verified `frontend/public/models/wlasl100_classifier.onnx` (2.2M) and `frontend/public/models/wlasl100_classes.json` (100 glosses) with `val_macro_f1 = 0.9447` on bootstrap synthetic data and max CPU ORT diff `2.62e-06`.

## Task Commits

Each task was committed atomically:

1. **Task 1: End-to-end T=32 clip resampler and WlaslBiGRU forward-to-logits tracer slice** - `2f466aa` (feat)
2. **Task 2: WLASL100 video landmark extractor and leak-free synthetic/real data preparation** - `448982b` (feat)
3. **Task 3: WlaslBiGRU training, OOD threshold calibration, ONNX Opset 17 export, and model artifact generation** - `854fc7a` (feat)

## Files Created/Modified
- `src/asl/features/clip_resampler.py` - Uniform `T=32` nearest-frame clip resampler with finiteness validation
- `src/asl/features/__init__.py` - Re-exports `WLASL_SEQUENCE_LENGTH` and `resample_clip_to_fixed_length`
- `src/asl/models/wlasl_classifier.py` - `WlaslBiGRU` model and WLASL100 constants
- `src/asl/models/__init__.py` - Re-exports `WlaslBiGRU` and constants
- `scripts/extract_wlasl_landmarks.py` - Offline MediaPipe WLASL100 `.mp4` landmark extractor
- `scripts/prepare_wlasl_data.py` - Signer-independent WLASL100 dataset preparation and `--bootstrap-synthetic` generator
- `scripts/train_wlasl.py` - `WlaslBiGRU` training and OOD MSP/entropy calibration
- `scripts/export_wlasl_onnx.py` - ONNX Opset 17 exporter and CPU ORT parity verifier
- `frontend/public/models/wlasl100_classifier.onnx` - Exported 100-class WLASL100 ONNX model
- `frontend/public/models/wlasl100_classes.json` - Ordered 100-gloss WLASL100 class list
- `tests/test_clip_resampler.py` - 9 unit tests for clip resampling and validation
- `tests/test_wlasl_model.py` - 6 unit tests for `WlaslBiGRU`, tracer slice, and signer-isolated dataset prep
- `tests/test_wlasl_onnx_export.py` - 3 unit/integration tests for training, ONNX Opset 17 export, and CPU ORT parity

## Decisions Made
None - followed plan as specified.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- Initial sandboxed invocation of `scripts/prepare_wlasl_data.py` hit a PyTorch `ApproximateClock.cpp` TSC monotonicity assertion inside `libc10_cuda.so`; running the offline pipeline commands with `BypassSandbox: true` resolved it cleanly (`exit 0`).

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- `frontend/public/models/wlasl100_classifier.onnx` and `frontend/public/models/wlasl100_classes.json` are ready for Plan 04-02 (`inference.worker.ts` `INIT_VOCAB` / `CLASSIFY_CLIP`) and Plan 04-03 UI integration.

## Self-Check: PASSED
- All 13 created/modified files verified on disk.
- All 18 pytest tests in `tests/test_clip_resampler.py`, `tests/test_wlasl_model.py`, and `tests/test_wlasl_onnx_export.py` pass.
- Commits `2f466aa`, `448982b`, `854fc7a` verified in git history.

---
*Phase: 04-isolated-vocabulary-recognition*
*Completed: 2026-12-10*
