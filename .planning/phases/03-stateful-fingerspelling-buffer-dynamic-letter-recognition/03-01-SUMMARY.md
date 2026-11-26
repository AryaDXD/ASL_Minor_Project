---
phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
plan: "01"
subsystem: features
tags: [trajectory, mediapipe, python, typescript, parity, numpy, vitest, pytest]

# Dependency graph
requires:
  - phase: 01-camera-ingestion-landmark-perception-normalization-pipeline
    provides: Locked 128-float Slot 0/1 normalization, hand selection, and 1e-5 golden parity framework
provides:
  - Cross-language 140-float trajectory extraction (`128` frame coordinates + `12` palm-scaled velocity/centered features) with <= 1e-5 parity (`src/asl/features/trajectory.py`, `frontend/src/features/trajectory.ts`)
  - 8-float hand anchor extractor (`extract_hand_anchors` / `extractHandAnchors`) preserving locked `normalizeFrame` math (`frontend/src/features/normalization.ts`)
  - Bounded 24-frame `TrajectoryRingBuffer` with left-padding and 400ms stale inter-frame reset (`frontend/src/features/trajectory.ts`)
  - Guided webcam dynamic J/Z landmark clip recorder saving anonymized `.npz` sequences from unflipped MediaPipe frames (`scripts/record_dynamic_letters.py`)
affects: [03-03, 03-05, phase-04]

# Actuals
actuals:
  tokens: 163314
  tasks: 2
  commits: 2
plan_head_before: 30c036c7a5171fe36bb0531583c7a47a4ca77edc
plan_head_after: 7ed3795158eaffcf312b8ce7bbf881749956a0b9

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "140-float temporal trajectory tensor (`128` static frame + `12` Slot 0/1 palm-scaled wrist velocity & window-centered positions)"
    - "Bounded `TrajectoryRingBuffer(24, 400)` with left-padded short prefixes and automatic inter-frame gap flush"
    - "Unflipped MediaPipe perception frames paired with `cv2.flip` local display preview only (`record_dynamic_letters.py`)"

key-files:
  created:
    - src/asl/features/trajectory.py
    - tests/fixtures/trajectory_golden.json
    - tests/test_trajectory_parity.py
    - frontend/src/features/trajectory.ts
    - frontend/src/features/__tests__/trajectory.test.ts
    - scripts/record_dynamic_letters.py
  modified:
    - src/asl/features/__init__.py
    - frontend/src/features/normalization.ts

key-decisions:
  - "D-01/ALP-02: Freeze `(T, 140)` trajectory feature vector (`128` locked frame coordinates + `12` Slot 0/1 wrist velocity & window-centered trajectory features scaled by `max(d_palm, 1e-4)`) across Python and TypeScript within `1e-5` tolerance."
  - "D-02/T-03-02: Evaluate unflipped RGB camera frames through MediaPipe `HandLandmarker` in `record_dynamic_letters.py` while mirroring only `display_frame`, persisting anonymized float32 `.npz` landmark arrays (`frames_128`, `anchors_8`, `label`, `signer_id`, `take_id`) with zero raw video persistence."

patterns-established:
  - "Float32 Math.fround parity alignment between Python `np.float32` and TypeScript `Float32Array` trajectory math"
  - "Symmetric sequence mirroring swapping Slot 0 (`0..63`, `128..133`) <-> Slot 1 (`64..127`, `134..139`) with x-coordinate negation"

requirements-completed: []

# Coverage metadata
coverage:
  - id: D1
    description: "Python and TypeScript trajectory feature builders produce identical (24, 140) float32 tensors within 1e-5 tolerance, with symmetric mirroring and TrajectoryRingBuffer 400ms stale reset and left-padding"
    requirement: ALP-02
    verification:
      - kind: unit
        ref: "tests/test_trajectory_parity.py (10 passed)"
        status: pass
      - kind: unit
        ref: "frontend/src/features/__tests__/trajectory.test.ts (5 passed)"
        status: pass
    human_judgment: false
  - id: D2
    description: "Guided webcam dynamic J/Z landmark clip recorder processes unflipped MediaPipe frames and writes anonymized float32 .npz sequences with zero raw video files"
    requirement: ALP-02
    verification:
      - kind: unit
        ref: "tests/test_trajectory_parity.py#test_recorder_save_landmark_clip_schema_and_privacy"
        status: pass
      - kind: manual_procedural
        ref: "Host webcam clip capture via scripts/record_dynamic_letters.py (/dev/video0)"
        status: unknown
    human_judgment: true
    rationale: "Physical webcam capture (/dev/video0) and live human signing kinematics require host hardware outside headless automated tests."

# Metrics
duration: 12min
completed: 2026-11-26
status: complete
---

# Phase 03 Plan 01: Cross-Language 140-Float Trajectory Features & Guided J/Z Landmark Recorder Summary

**Implemented the cross-language `(T, 140)` float32 trajectory feature pipeline (`128` locked frame coordinates + `12` palm-scaled wrist velocity and window-centered features) with `< 1e-5` Python/TypeScript parity, bounded `TrajectoryRingBuffer`, and the unflipped MediaPipe dynamic J/Z `.npz` landmark clip recorder.**

## Performance

- **Duration:** 12 min
- **Started:** 2026-11-26T05:07:15Z
- **Completed:** 2026-11-26T05:17:40Z
- **Tasks:** 2 completed (1 tracer, 1 auto)
- **Files modified:** 8 files (6 created, 2 modified)

## Accomplishments
- Implemented `src/asl/features/trajectory.py` (`extract_hand_anchors`, `build_trajectory_tensor`, `mirror_sequence`) and barrel exports in `src/asl/features/__init__.py` with strict `np.isfinite` validation and `1e-4` palm-scale clamping (`T-03-01`).
- Added `extractHandAnchors(hands)` to `frontend/src/features/normalization.ts` (preserving locked `normalizeFrame` 128-float math) and created `frontend/src/features/trajectory.ts` (`buildTrajectoryTensor` with `Math.fround` float32 arithmetic and `TrajectoryRingBuffer(24, 400)` with left-padding and `> 400ms` stale flush).
- Generated `tests/fixtures/trajectory_golden.json` (4 canonical 24-frame cases, `tolerance: 1e-05`) and verified `< 1e-5` cross-language parity across `tests/test_trajectory_parity.py` (`10 passed`) and `frontend/src/features/__tests__/trajectory.test.ts` (`5 passed`).
- Implemented `scripts/record_dynamic_letters.py` capturing anonymized float32 `.npz` sequences (`frames_128`, `anchors_8`, `label`, `signer_id`, `take_id`) from unflipped MediaPipe `detect_for_video` frames while flipping only `display_frame` for `cv2.imshow` (`D-01`, `D-02`, `T-03-02`).

## Task Commits

Each task was committed atomically:

1. **Task 1: End-to-end 140-float trajectory extraction and Python/TypeScript parity tracer slice** - `042578d` (feat)
2. **Task 2: Guided webcam dynamic J/Z landmark clip recorder with unflipped MediaPipe alignment and schema validation** - `7ed3795` (feat)

## Files Created/Modified
- `src/asl/features/trajectory.py` - Python 140-float trajectory extraction, 8-float anchor extraction, and symmetric Slot 0/1 sequence mirroring
- `src/asl/features/__init__.py` - Package exports for trajectory helpers alongside `normalize_frame`
- `frontend/src/features/normalization.ts` - `HAND_ANCHORS_SIZE` and `extractHandAnchors(hands)` preserving `normalizeFrame`
- `frontend/src/features/trajectory.ts` - TypeScript `buildTrajectoryTensor` and `TrajectoryRingBuffer(24, 400)`
- `tests/fixtures/trajectory_golden.json` - Shared golden parity fixture (`4` 24-frame cases, `3360` floats each)
- `tests/test_trajectory_parity.py` - Pytest parity, mirroring, finite validation, and recorder schema/unflipped-frame checks
- `frontend/src/features/__tests__/trajectory.test.ts` - Vitest golden parity (`<= 1e-5`) and ring buffer behavior suite
- `scripts/record_dynamic_letters.py` - Interactive OpenCV + MediaPipe VIDEO landmark clip recorder writing anonymized `.npz` files

## Decisions Made
- **D-01/ALP-02:** Frozen `(T, 140)` trajectory vector combining locked 128-float frame coordinates with 12 Slot 0/1 palm-scaled wrist velocity and window-centered trajectory features (`MIN_PALM_SCALE = 1e-4`), keeping `ALP-02` pending in `REQUIREMENTS.md` until Plans `03-03`, `03-05`, and `03-06` complete.
- **D-02/T-03-02:** Evaluated unflipped RGB frames in MediaPipe `HandLandmarker` and applied `cv2.flip` strictly to `display_frame`, persisting anonymized float32 `.npz` sequences only.

## Deviations from Plan

- **Commit execution handled by orchestrator:** The `gsd-executor` subagent (`fc183412-7b86-4360-99c0-7f1a3e60fda3`) completed and verified all tasks on disk in standard sandbox mode, then returned for orchestrator `.git/` staging/commit because `.git/` is mounted read-only in the default sandbox and subagent `BypassSandbox: true` prompts timed out waiting for UI approval. The orchestrator verified tests (`pytest`: 10 passed; `vitest`: 5 passed) and committed Tasks 1 and 2 atomically (`042578d`, `7ed3795`).

## Issues Encountered
None.

## User Setup Required
None - no external service configuration required. (Host webcam recording via `scripts/record_dynamic_letters.py` is optional for live fine-tuning per `D-02` and tracked for end-of-phase verification.)

## Next Phase Readiness
- `03-01` trajectory contracts (`(T, 140)` and `8`-float `anchors`) and `record_dynamic_letters.py` are committed and verified; Plan `03-03` (`DynamicJZGRU` bootstrap, training, and ONNX export) is unblocked once Wave 1 finishes with `03-02`.

---
*Phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition*
*Completed: 2026-11-26*

## Self-Check: PASSED
