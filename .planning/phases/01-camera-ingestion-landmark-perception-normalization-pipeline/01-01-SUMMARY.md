---
phase: 01-camera-ingestion-landmark-perception-normalization-pipeline
plan: 01
subsystem: testing
tags: [landmarks, normalization, parity, python, typescript, pytest, vitest]

requires: []
provides:
  - "Deterministic landmark normalization engine in Python (NumPy) and TypeScript (Float32Array)"
  - "Rigid anatomical palm distance denominator d_palm = ||P9 - P0|| with division-by-zero clamping (scale 1.0 when d_palm < 1e-6)"
  - "128-float feature vector contract: Slot 0 (Left 64 floats) + Slot 1 (Right 64 floats) with binary presence flags"
  - "Cross-language golden JSON test suite with 9 multi-hand, zero-hand, fist, scale-extreme, and degenerate cases"
  - "Unified npm test:parity command running Pytest and Vitest in sequence"
affects:
  - "01-camera-ingestion-landmark-perception-normalization-pipeline (plans 02 and 03)"
  - "02-static-alphabet-modeling-cpu-browser-inference"
  - "03-stateful-fingerspelling-buffer-dynamic-letter-recognition"
  - "04-isolated-vocabulary-recognition"

actuals:
  tokens: 45930
  tasks: 3
  commits: 3
  plan_head_before: 87024731160cd15d3dd2bc77ad02e0b8d4d57313
  plan_head_after: edfce30426765a89ee87121033b8a265f5b69a72

tech-stack:
  added:
    - "@mediapipe/tasks-vision ^0.10.14"
    - "react ^18.3.1"
    - "react-dom ^18.3.1"
    - "lucide-react ^0.460.0"
    - "typescript ^5.7.2"
    - "vite ^6.0.0"
    - "vitest ^2.1.8"
    - "numpy 1.26.4"
    - "pytest 9.2.0"
  patterns:
    - "Rigid anatomical palm distance normalization (D-04)"
    - "128-float interleaved multi-hand tensor with presence flags (D-01..D-03)"
    - "Shared standalone golden JSON test fixtures across Python and TypeScript (D-05)"
    - "Math.fround single-precision float32 arithmetic matching np.float32 within 1e-5 (D-06)"
    - "Unified root npm test:parity cross-language test runner (D-08)"

key-files:
  created:
    - "src/asl/features/normalization.py"
    - "frontend/src/features/normalization.ts"
    - "frontend/src/types/landmarks.ts"
    - "tests/fixtures/normalization_golden.json"
    - "tests/test_normalization_parity.py"
    - "frontend/src/features/__tests__/normalization.test.ts"
    - "frontend/package.json"
    - "frontend/tsconfig.json"
    - "frontend/vite.config.ts"
    - "pyproject.toml"
    - "package.json"
  modified:
    - ".gitignore"

key-decisions:
  - "Fixed Left-Right slot ordering: Slot 0 = Left hand (0..63), Slot 1 = Right hand (64..127) with binary presence flags (D-02, D-03)"
  - "Interleaved coordinate flattening [x0, y0, z0, ..., x20, y20, z20] (D-01)"
  - "Rigid palm distance d_palm = ||P9 - P0|| with >= 1e-6 clamping prevents division-by-zero without distorting clenched fists (D-04, T-01-01)"
  - "Strict 1e-5 absolute numerical tolerance threshold for cross-language float32 parity (D-06)"

patterns-established:
  - "Deterministic landmark normalization with wrist at origin and rigid palm scaling"
  - "Golden vector cross-language test rig shared identically between Pytest and Vitest"

requirements-completed:
  - LND-03
  - LND-04

coverage:
  - id: D1
    description: "Python and TypeScript deterministic normalization modules producing 128-float tensors"
    requirement: LND-03
    verification:
      - kind: unit
        ref: "tests/test_normalization_parity.py#test_all_golden_cases_parity"
        status: pass
      - kind: unit
        ref: "frontend/src/features/__tests__/normalization.test.ts#all golden cases normalization parity within 1e-5 tolerance"
        status: pass
    human_judgment: false
  - id: D2
    description: "Automated cross-language parity rig asserting <= 1e-5 numerical error via npm run test:parity"
    requirement: LND-04
    verification:
      - kind: integration
        ref: "npm run test:parity"
        status: pass
    human_judgment: false

duration: 24min
completed: 2026-11-24
status: complete
---

# Phase 01 Plan 01: Normalization Core & Parity Rig Summary

**Deterministic landmark normalization pipeline and cross-language parity test rig with strict 1e-5 float32 numerical parity between Python and TypeScript**

## Performance

- **Duration:** 24 min
- **Started:** 2026-11-24T14:24:00Z
- **Completed:** 2026-11-24T14:48:40Z
- **Tasks:** 3
- **Files modified:** 15

## Accomplishments

- Implemented Python reference landmark normalizer in `src/asl/features/normalization.py` using NumPy float32, translating wrist (P0) to origin and scaling coordinates by rigid anatomical palm distance $d_{palm} = \|P_9 - P_0\|$.
- Implemented TypeScript client landmark normalizer in `frontend/src/features/normalization.ts` using `Math.fround` single-precision arithmetic producing identical `Float32Array` representations.
- Established 128-float feature contract: Slot 0 Left Hand (indices 0..62 coordinates + index 63 presence flag), Slot 1 Right Hand (indices 64..126 coordinates + index 127 presence flag), unpopulated slots zero-filled with presence flag 0.0.
- Implemented division-by-zero clamping ($d_{palm} \ge 1e-6$, scale defaulting to 1.0) and tested zero-palm degenerate vectors, proving finite float32 outputs with zero NaNs or Infs (T-01-01, T-01-02).
- Created comprehensive golden test fixture in `tests/fixtures/normalization_golden.json` covering canonical right hand, single left hand, two hands, zero hands, clenched fist, scale extremes (distant vs near), degenerate zero palm, and duplicate handedness score selection.
- Created root `package.json` with npm workspaces and unified `npm run test:parity` script running Pytest (9 tests) and Vitest (9 tests) in sequence in under 1 second.

## Task Commits

Each task was committed atomically:

1. **Task 1: End-to-end normalization parity slice for canonical right hand** - `ca904a3` (feat)
2. **Task 2: Comprehensive multi-hand normalization expansion with edge cases and denominator clamping** - `fd3be51` (feat)
3. **Task 3: Unified cross-language parity orchestration script and root package setup** - `edfce30` (feat)

## Files Created/Modified

- `src/asl/features/normalization.py` - Python reference normalizer mapping 21 landmarks into 128-float tensor
- `src/asl/__init__.py` - Python ASL package marker
- `src/asl/features/__init__.py` - Features package marker exporting `normalize_frame`
- `frontend/src/features/normalization.ts` - TypeScript normalization module matching Python reference within 1e-5
- `frontend/src/types/landmarks.ts` - TypeScript interfaces for LandmarkPoint, HandDetection, and tensor constants
- `tests/fixtures/normalization_golden.json` - 9 golden test cases with expected normalized float outputs
- `tests/test_normalization_parity.py` - Pytest parity test suite asserting 128-float contract and tolerance
- `frontend/src/features/__tests__/normalization.test.ts` - Vitest parity test suite asserting parity against golden cases
- `pyproject.toml` - Python project configuration configuring pytest pythonpath
- `frontend/package.json` - Frontend package configuration with React, Vitest, TypeScript, MediaPipe Tasks Vision
- `frontend/tsconfig.json` - Frontend TypeScript compiler options
- `frontend/vite.config.ts` - Vite and Vitest configuration
- `package.json` - Root package with workspaces and unified `test:parity` script
- `.gitignore` - Project ignore rules for venv, node_modules, caches, and build outputs

## Decisions Made

- Fixed Left-Right slot ordering: Slot 0 = Left hand, Slot 1 = Right hand. Each slot contains 63 landmark coordinates + 1 binary presence flag = 64 floats per hand (total 128 floats per frame) per D-02 and D-03.
- Interleaved coordinate flattening: `[x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]` rather than planar grouping per D-01.
- Rigid Anatomical Palm Distance: Euclidean distance between Landmark 0 (Wrist) and Landmark 9 (Middle Finger MCP) is used as the normalization denominator ($d_{palm} = \|P_9 - P_0\|$) per D-04, preventing fist and open-hand scale distortion.
- Clamped denominator: $d_{palm} < 1e-6$ falls back to scale = 1.0, eliminating division-by-zero crashes (T-01-01).
- Single-command parity validation: `npm run test:parity` runs Pytest in `.venv` and Vitest in `frontend`, validating numerical parity in < 1s (D-08).

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Pytest module resolution for local package**
- **Found during:** Task 1 (Running test_normalization_parity.py)
- **Issue:** Pytest failed to resolve `from asl.features.normalization import ...` because `src/` was not in pythonpath.
- **Fix:** Created `pyproject.toml` specifying `[tool.pytest.ini_options] pythonpath = ["src"]`.
- **Files modified:** `pyproject.toml`
- **Verification:** `.venv/bin/pytest tests/test_normalization_parity.py -v` ran and passed cleanly.
- **Committed in:** `ca904a3` (Task 1 commit)

**2. [Rule 3 - Blocking] Updated .gitignore to exclude node_modules and build artifacts**
- **Found during:** Task 1 (Inspecting untracked files after npm install)
- **Issue:** `.gitignore` only had `.venv/`, leaving `node_modules` and test caches exposed to git tracking.
- **Fix:** Added `node_modules/`, `dist/`, `__pycache__/`, `*.pyc`, `.pytest_cache/` to `.gitignore`.
- **Files modified:** `.gitignore`
- **Verification:** `git status` confirmed `node_modules` was properly ignored.
- **Committed in:** `ca904a3` (Task 1 commit)

---

**Total deviations:** 2 auto-fixed (both Rule 3 blocking build/tooling issues).
**Impact on plan:** Both fixes necessary for standard repository tooling and clean git tracking. No scope creep.

## Issues Encountered

None. Implementation matched all specifications in 01-01-PLAN.md, CONTEXT.md, and RESEARCH.md.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Mathematical feature contract (128-float tensor, wrist at origin, rigid palm bone scale) is completely frozen and verified.
- Wave 2 (Plan 02) can proceed immediately with camera ingestion (`CameraFeed.tsx`, `DeviceSelector.tsx`, `StatusAlerts.tsx`, and `useWebcam.ts`).

## Self-Check: PASSED

- All 15 created/modified files confirmed on disk.
- All 3 commits (`ca904a3`, `fd3be51`, `edfce30`) confirmed in git history.
- `npm run test:parity` executed and verified green.
