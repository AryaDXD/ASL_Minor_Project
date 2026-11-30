---
phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
plan: 08
subsystem: perception-and-training-gates
tags: [normalization, inference-worker, onnx, dynamic-jz, python-o, security]

# Dependency graph
requires:
  - phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
    provides: "Static 128-float normalization, inference.worker.ts CLASSIFY pipeline, DynamicJZGRU training & ONNX export"
provides:
  - "Number.isFinite sanitization in writeHandSlot (normalization.ts) and ERROR rejection in inference.worker.ts"
  - "Non-strippable ValueError ALP-02 quality, finite-weight, and CPU ORT parity gates in train_dynamic.py and export_dynamic_onnx.py"
affects: [phase-03-verification, phase-04-wlasl-inference]

# Actuals (#2632)
actuals:
  tokens: 21860
  tasks: 2
  commits: 3
  plan_head_before: bf35c15f2cdecdffedd50111436e3a40ca0a8d58
  plan_head_after: 14c309625ccdbac419caf7f919e4da502b832324

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Finite-float boundary validation before WASM ONNX inference (T-03-15 / WR-03)"
    - "Explicit ValueError raises for ML quality & parity gates instead of strippable assert (T-03-16 / WR-05)"

key-files:
  created: []
  modified:
    - frontend/src/features/normalization.ts
    - frontend/src/features/__tests__/normalization.test.ts
    - frontend/src/workers/inference.worker.ts
    - frontend/src/workers/__tests__/inference.worker.test.ts
    - scripts/train_dynamic.py
    - scripts/export_dynamic_onnx.py
    - tests/test_dynamic_model.py
    - tests/test_dynamic_onnx_export.py

key-decisions:
  - "Sanitize non-finite landmark coordinates to 0 in writeHandSlot while rejecting non-finite 128-float tensors with an ERROR envelope in inference.worker.ts prior to isZeroPresence and session.run."
  - "Enforce all ALP-02 Macro-F1, false-positive rate, finite-weight, and < 1e-5 CPU ORT parity gates via explicit ValueError raises so python -O cannot strip them."

patterns-established:
  - "Defense-in-depth finite validation across both feature extraction and worker boundary"

requirements-completed:
  - ALP-02

coverage:
  - id: D1
    description: "Sanitize non-finite static 128-float landmark coordinates to 0 in normalization.ts and reject non-finite tensors with ERROR in inference.worker.ts"
    requirement: "ALP-02"
    verification:
      - kind: unit
        ref: "npm --prefix frontend test -- -t \"normalization|inference.worker\" --run"
        status: pass
    human_judgment: false
  - id: D2
    description: "Replace strippable assert gates with explicit ValueError raises in scripts/train_dynamic.py and scripts/export_dynamic_onnx.py verified under python -O"
    requirement: "ALP-02"
    verification:
      - kind: unit
        ref: ".venv/bin/pytest tests/test_dynamic_model.py tests/test_dynamic_onnx_export.py -v"
        status: pass
    human_judgment: false

# Metrics
duration: 5min
completed: 2026-11-30
status: complete
---

# Phase 03 Plan 08: Non-Finite Tensor & Non-Strippable Gate Hardening Summary

**Sanitized non-finite 128-float landmark coordinates in `normalization.ts` / `inference.worker.ts` and replaced strippable `assert` gates in `train_dynamic.py` / `export_dynamic_onnx.py` with explicit `ValueError` raises.**

## Performance

- **Duration:** 5 min
- **Started:** 2026-11-30T09:29:04Z
- **Completed:** 2026-11-30T09:33:58Z
- **Tasks:** 2
- **Files modified:** 8

## Accomplishments
- Guarded `dPalm` and per-coordinate `(vx, vy, vz)` outputs in `writeHandSlot` (`frontend/src/features/normalization.ts`) with `Number.isFinite`, sanitizing `NaN`/`Infinity` to `0`.
- Added a `Number.isFinite` loop in `inference.worker.ts` `CLASSIFY` right after the 128-float length check and before `validateHandAnchors`/`isZeroPresence`/`session.run`, returning `{ type: 'ERROR', error: 'Invalid tensor input: non-finite value at index ...' }`.
- Replaced all four ALP-02 quality `assert`s in `evaluate_dynamic_model` and the finite-weight `assert` in `run_training_pipeline` (`scripts/train_dynamic.py`) as well as the ORT parity `assert` in `export_dynamic_and_verify` (`scripts/export_dynamic_onnx.py`) with explicit `raise ValueError(...)`.
- Added TDD unit tests covering `NaN`/`Infinity` in `normalization.test.ts` and `inference.worker.test.ts`, and `python -O` subprocess enforcement tests in `tests/test_dynamic_model.py` and `tests/test_dynamic_onnx_export.py`.

## Task Commits

Each task was committed atomically:

1. **Task 1: Add Number.isFinite validation on 128-float static tensor in normalization.ts and inference.worker.ts (WR-03, ALP-02)** - `ee5d530` (fix)
2. **Task 2: Replace strippable assert gates with ValueError raises in train_dynamic.py and export_dynamic_onnx.py (WR-05, ALP-02)** - `14c3096` (fix)

## Deviations from Plan

None - plan executed exactly as written.

## Verification

- `npm --prefix frontend test -- -t "normalization|inference.worker" --run`: 3 test files passed (31 passed, 145 skipped by filter).
- `.venv/bin/pytest tests/test_dynamic_model.py tests/test_dynamic_onnx_export.py -v`: 14 passed.
- Full regression check:
  - `.venv/bin/pytest -v`: 45 passed.
  - `npm --prefix frontend test -- --run`: 16 test files passed, 179 tests passed.
  - `npm --prefix frontend run build`: `tsc && vite build` exited 0.

## Self-Check: PASSED

- Verified all 8 modified files exist on disk.
- Verified commits `ee5d530` and `14c3096` are ancestors of `HEAD`.
