---
phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
plan: "03"
subsystem: ml-training-onnx
tags: [pytorch, gru, onnx, opset-17, onnxruntime, dynamic-jz, synthetic-bootstrap]

# Dependency graph
requires:
  - phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition (03-01)
    provides: 140-float build_trajectory_tensor, mirror_sequence, and anonymized .npz clip schema
  - phase: 02-static-alphabet-modeling-cpu-browser-inference
    provides: Partitioned Phase 2 alphabet_{train,val,test}.npz source handshapes and Opset 17 export pattern
provides:
  - Leak-free dynamic J/Z synthetic trajectory bootstrap and recorded webcam-clip merger (`scripts/prepare_dynamic_data.py`)
  - Compact `DynamicJZGRU` temporal classifier `(batch, 24, 140) -> (batch, 3)` (`src/asl/models/dynamic_jz.py`, `src/asl/models/__init__.py`)
  - AdamW + early-stopping trainer and static `'I'`/`'D'` hold & lateral-bounce false-positive evaluator (`scripts/train_dynamic.py`)
  - Opset 17 ONNX model `frontend/public/models/dynamic_jz.onnx` (~136 KB) and class map `frontend/public/models/dynamic_jz_classes.json` (`["J", "Z", "Non-Dynamic"]`) with <= 2.15e-6 CPU ORT parity (`scripts/export_dynamic_onnx.py`)
affects: [03-05, 03-06, phase-06]

# Actuals
actuals:
  tokens: 55760
  tasks: 3
  commits: 3
plan_head_before: 14aee8d28bb475977c07ebd3b15b59fbe29394b3
plan_head_after: a88678da6979eeeb34b3c7b766c563bb62a8a1d7

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Partition-first synthesis: extract Phase 2 I/D/other handshapes inside each split BEFORE synthesizing strokes, scaling, or symmetric mirror_sequence twins"
    - "Hard Non-Dynamic negatives covering stationary I/D holds, lateral I/D bounces, partial (<40%) strokes, and transitions"
    - "Safe serialization: np.load(..., allow_pickle=False) and torch.load(..., weights_only=True) throughout data prep, training, and ONNX export"

key-files:
  created:
    - scripts/prepare_dynamic_data.py
    - src/asl/models/dynamic_jz.py
    - scripts/train_dynamic.py
    - scripts/export_dynamic_onnx.py
    - tests/test_dynamic_model.py
    - tests/test_dynamic_onnx_export.py
    - frontend/public/models/dynamic_jz.onnx
    - frontend/public/models/dynamic_jz_classes.json
  modified:
    - src/asl/models/__init__.py

key-decisions:
  - "D-01/D-02/ALP-02: Isolate Phase 2 alphabet_{train,val,test}.npz source handshapes and group-split recorded clips by signer_id/take_id prior to trajectory synthesis and mirroring to eliminate cross-split twin leakage."
  - "D-03/T-03-06: Export compact DynamicJZGRU (Linear(140,64)+ReLU+Dropout(0.2)+GRU(64,64)+Linear(64,3)) to ONNX Opset 17 (dynamo=False) achieving Macro-F1 0.9995, 0.0013 Non-Dynamic FP rate (0.0 on static I/D holds and lateral bounces), and max ORT CPU diff 2.15e-6."

patterns-established:
  - "Subtype-tagged hard negative evaluation verifying 0.0% false positive rates on stationary I/D holds and lateral double-letter bounces"
  - "Strict weights_only=True checkpoint deserialization and dynamic batch_size ONNX export with multi-batch CPU ORT parity checks (1, 8, 32)"

requirements-completed:
  - ALP-02

# Coverage metadata
coverage:
  - id: D1
    description: "Leak-free dynamic J/Z synthetic bootstrap and webcam-clip merger isolates splits prior to trajectory synthesis and mirroring"
    requirement: ALP-02
    verification:
      - kind: unit
        ref: "tests/test_dynamic_model.py#test_prepare_dynamic_datasets_preserves_split_and_take_isolation"
        status: pass
    human_judgment: false
  - id: D2
    description: "DynamicJZGRU achieves >= 0.90 Macro-F1 (0.9995) and < 2% Non-Dynamic false-positive rate (0.0013 overall, 0.0 on static I/D holds & lateral bounces)"
    requirement: ALP-02
    verification:
      - kind: unit
        ref: "tests/test_dynamic_model.py (8 passed)"
        status: pass
    human_judgment: false
  - id: D3
    description: "Opset 17 dynamic_jz.onnx (~136 KB) and dynamic_jz_classes.json pass onnx.checker and achieve < 1e-5 CPU ORT parity across batches 1, 8, and 32 (max diff 2.15e-6)"
    requirement: ALP-02
    verification:
      - kind: unit
        ref: "tests/test_dynamic_onnx_export.py (4 passed)"
        status: pass
    human_judgment: false

# Metrics
duration: 11min
completed: 2026-11-26
status: complete
---

# Phase 03 Plan 03: Dynamic J/Z Synthetic Bootstrap, DynamicJZGRU Training & ONNX Opset 17 Export Summary

**Built the leak-free dynamic J/Z synthetic bootstrap and webcam-clip merger, trained `DynamicJZGRU` to `0.9995` Macro-F1 (`0.0%` false positives on static `I`/`D` holds and lateral bounces), and exported Opset 17 `frontend/public/models/dynamic_jz.onnx` (`136 KB`) with `2.15e-6` max CPU ORT parity.**

## Performance

- **Duration:** 11 min
- **Started:** 2026-11-26T05:31:50Z
- **Completed:** 2026-11-26T11:15:20Z
- **Tasks:** 3 completed (1 tracer, 2 auto)
- **Files modified:** 9 tracked files (8 created, 1 modified; plus gitignored training outputs in `data/`)

## Accomplishments
- Implemented `src/asl/models/dynamic_jz.py` (`DynamicJZGRU`, `DYNAMIC_SEQUENCE_LENGTH = 24`, `DYNAMIC_INPUT_DIM = 140`, `DYNAMIC_CLASSES = ["J", "Z", "Non-Dynamic"]`) and updated `src/asl/models/__init__.py`.
- Implemented `scripts/prepare_dynamic_data.py` partitioning Phase 2 `alphabet_{train,val,test}.npz` sources and any recorded `data/raw/dynamic_letters/*.npz` clips by `signer_id`/`take_id` prior to `J`/`Z` stroke synthesis, symmetric `mirror_sequence` twins, and hard `Non-Dynamic` negatives (`static_hold`, `lateral_bounce`, `partial_j`, `partial_z`, `transition`, `idle`).
- Trained `DynamicJZGRU` via `scripts/train_dynamic.py` (`best_epoch: 30`, `macro_f1: 0.999515`, `non_dynamic_fp_rate: 0.001325`, `static_id_hold_fp_rate: 0.0`, `lateral_bounce_fp_rate: 0.0`), writing gitignored `data/models/dynamic_jz.pth` and `data/models/dynamic_jz_metrics.json`.
- Exported Opset 17 `frontend/public/models/dynamic_jz.onnx` (`138,987` bytes) and `frontend/public/models/dynamic_jz_classes.json` via `scripts/export_dynamic_onnx.py` (`weights_only=True`, `dynamo=False`), passing `onnx.checker.check_model` and CPU ORT parity across batches `1` (`5.36e-7`), `8` (`1.43e-6`), and `32` (`2.15e-6`), with `12 passed, 0 skipped` across `tests/test_dynamic_model.py` and `tests/test_dynamic_onnx_export.py`.

## Task Commits

Each task was committed atomically:

1. **Task 1: Leak-free dynamic trajectory dataset bootstrap and DynamicJZGRU architecture tracer slice** - `abbb42d` (feat)
2. **Task 2: DynamicJZGRU training, evaluation on real static negatives, and checkpoint serialization** - `211be83` (feat)
3. **Task 3: ONNX Opset 17 dynamic_jz.onnx export, metadata generation, and CPU ORT numerical parity** - `a88678d` (feat)

## Files Created/Modified
- `src/asl/models/dynamic_jz.py` - PyTorch `DynamicJZGRU` sequence model and architecture constants
- `src/asl/models/__init__.py` - Barrel exports for `DynamicJZGRU` and `DYNAMIC_*` constants
- `scripts/prepare_dynamic_data.py` - Partition-isolated synthetic J/Z/Non-Dynamic generator and webcam clip merger
- `scripts/train_dynamic.py` - AdamW + early-stopping trainer and subtype false-positive evaluator
- `scripts/export_dynamic_onnx.py` - `weights_only=True` Opset 17 ONNX exporter and CPU ORT parity verifier
- `tests/test_dynamic_model.py` - Model shape/gradient, split-isolation, convergence, and threshold tests (`8 passed`)
- `tests/test_dynamic_onnx_export.py` - Opset 17 graph, metadata, and CPU ORT parity tests (`4 passed`)
- `frontend/public/models/dynamic_jz.onnx` - Exported Opset 17 `DynamicJZGRU` binary (`136 KB`)
- `frontend/public/models/dynamic_jz_classes.json` - Canonical `["J", "Z", "Non-Dynamic"]` label array

## Decisions Made
- **Split-before-synthesis isolation:** Partitioned Phase 2 source handshapes and group-split recorded clips prior to generating trajectories and mirrored twins, preventing cross-split leakage.
- **Hard negative calibration:** Added explicit `static_hold` and `lateral_bounce` subtypes on `'I'` and `'D'` frames, achieving `0.0%` false-positive rate on both categories on the test partition.

## Deviations from Plan

- **Resumed after quota halt (`9df8a2a7`):** The initial `03-03` subagent wrote all source/test files and ran Tasks 1–2 (`prepare_dynamic_data.py`, `train_dynamic.py`) before encountering a `RESOURCE_EXHAUSTED (429)` error prior to Task 3 ONNX export execution and commits. Upon resuming, the orchestrator ran `scripts/export_dynamic_onnx.py`, verified all 12 tests in `tests/test_dynamic_model.py` and `tests/test_dynamic_onnx_export.py` passed (`0` skipped), and committed Tasks 1–3 atomically.

## Issues Encountered
- Initial `03-03` subagent stopped with HTTP 429 quota exhaustion before running `export_dynamic_onnx.py`; resolved cleanly on resume.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `frontend/public/models/dynamic_jz.onnx` and `dynamic_jz_classes.json` are deployed and verified on disk; Plan `03-05` (`inference.worker.ts` dual model loading) is unblocked once `03-04` completes Wave 2.

---
*Phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition*
*Completed: 2026-11-26*

## Self-Check: PASSED
