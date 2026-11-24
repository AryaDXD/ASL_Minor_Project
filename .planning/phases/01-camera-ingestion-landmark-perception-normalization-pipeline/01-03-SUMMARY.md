---
phase: 01-camera-ingestion-landmark-perception-normalization-pipeline
plan: 03
subsystem: frontend
tags: [landmarks, mediapipe, perception, canvas, skeleton, normalization, react, vitest]

requires:
  - "01-01"
  - "01-02"
provides:
  - "Client-side MediaPipe Tasks Vision JS HandLandmarker running in VIDEO mode locally on CPU"
  - "Toggleable HTML5 canvas skeleton overlay rendering 21 3D landmarks and 21 interconnecting bones"
  - "End-to-end perception-to-normalization pipeline feeding live landmarks into 128-float Float32Array tensors"
  - "Interactive Normalization Inspector debug panel displaying presence flags, d_palm, and origin check"
  - "Framing boundary alerts in StatusAlerts when landmarks drift near edges"
  - "Integration test suite validating end-to-end perception to normalization flow"
affects:
  - "02-static-alphabet-modeling-cpu-browser-inference"
  - "03-stateful-fingerspelling-buffer-dynamic-letter-recognition"

actuals:
  tokens: 13729
  tasks: 3
  commits: 3
  plan_head_before: 51e7c02f4540cceb2a4042aee38fcb128ef9b114
  plan_head_after: e59636155017bce112cb4602fa2d1c67455ffa0b

tech-stack:
  added: []
  patterns:
    - "Local pinned MediaPipe task bundle in public/models/hand_landmarker.task (T-01-06)"
    - "Monotonically-incrementing timestamp loop via requestVideoFrameCallback"
    - "Memory leak prevention with explicit landmarker.close() on unmount (T-01-07)"
    - "HTML5 canvas overlay with CSS scaleX(-1) mirror matching video container"
    - "Live conversion of MediaPipe detections into deterministic 128-float tensors"

key-files:
  created:
    - "frontend/public/models/hand_landmarker.task"
    - "frontend/src/hooks/useHandLandmarker.ts"
    - "frontend/src/components/SkeletonOverlay.tsx"
    - "frontend/src/__tests__/useHandLandmarker.test.ts"
    - "frontend/src/__tests__/SkeletonOverlay.test.tsx"
    - "frontend/src/__tests__/perception.test.ts"
  modified:
    - "frontend/src/App.tsx"
    - "frontend/src/features/normalization.ts"
    - "package.json"
    - ".gitignore"

key-decisions:
  - "MediaPipe HandLandmarker pinned locally at /models/hand_landmarker.task and CPU delegate used for consistent performance on standard laptops (LND-01, T-01-06)"
  - "Monotonically increasing timestamps enforced before calling detectForVideo to prevent runtime crashes (Pitfall 2)"
  - "SkeletonOverlay canvas positioned absolute over video with identical scaleX(-1) mirroring, aligning drawn coordinates directly with mirrored preview (LND-02, Pitfall 1)"
  - "Accessible high-contrast palette for multi-hand skeleton: Emerald green (#10b981) for Right hand, Cyan (#06b6d4) for Left hand"
  - "Live normalization inspector debug panel exposes internal feature representation: Left/Right presence flags (indices 63, 127), rigid palm distance d_palm, and origin check"
  - "StatusAlerts updated with framing boundary warning when any landmark coordinates drift near frame edges (x, y not in [0.05, 0.95])"

patterns-established:
  - "Client-side perception lifecycle hook useHandLandmarker with monotonic frame presentation and clean unmount teardown"
  - "Canvas overlay synchronized with mirrored video container for real-time 3D landmark visualization"
  - "Live pipeline feeding camera perception directly into 128-float deterministic normalization tensors in local memory"

requirements-completed:
  - LND-01
  - LND-02

duration: 14min
completed: 2026-11-24
status: complete
---

# Phase 01 Plan 03: Landmark Perception & Skeleton Overlay Summary

**Client-side 21 3D hand landmark perception via MediaPipe Tasks Vision JS, toggleable HTML5 canvas skeleton overlay with distinct hand palettes, and live end-to-end integration into deterministically normalized 128-float feature tensors.**

## Performance

- **Duration:** 14 min
- **Started:** 2026-11-24T15:06:15Z
- **Completed:** 2026-11-24T15:20:41Z
- **Tasks:** 3
- **Files created/modified:** 10

## Accomplishments

- Pinned the official Google MediaPipe `hand_landmarker.task` model bundle locally in `frontend/public/models/hand_landmarker.task`, mitigating remote tampering threats (T-01-06) and guaranteeing zero remote network calls for vision inference.
- Implemented `useHandLandmarker` React hook executing `HandLandmarker` in `VIDEO` mode on CPU with strictly monotonic timestamping, robust frame processing via `requestVideoFrameCallback`, and clean unmount teardown via `landmarker.close()` to prevent WASM memory leaks (T-01-07).
- Created `SkeletonOverlay` component rendering 21 circular joint dots and 21 interconnecting bone lines across standard kinematic hand topology with high-contrast distinct color coding: Emerald green (`#10b981`) for Right hand and Cyan (`#06b6d4`) for Left hand.
- Synchronized canvas coordinates with mirrored video preview via CSS `scaleX(-1)`, eliminating visual coordinate inversion and preventing double-mirroring bugs (Pitfall 1).
- Wired live landmark streams directly into `normalizeFrame` (`frontend/src/features/normalization.ts`), continuously generating deterministic 128-float `Float32Array` feature vectors without pixel extraction or network egress (DEP-03).
- Added collapsible "Live Normalization Inspector" debug panel in `App.tsx` displaying real-time hand presence flags (indices 63 and 127), rigid palm distance denominators $d_{palm} = \|P_9 - P_0\|$, and origin verification (`[0.000, 0.000, 0.000]`).
- Updated `StatusAlerts` to warn users when hands drift close to frame boundaries ($x, y \notin [0.05, 0.95]$).
- Comprehensive test coverage: 46 Vitest tests green across unit, component, integration, and security suites, and 9 Pytest parity tests green.

## Task Commits

Each task was committed atomically:

1. **Task 1: End-to-end client-side landmark perception tracer slice with MediaPipe Tasks Vision** - `028c347` (feat)
2. **Task 2: Toggleable canvas skeleton overlay rendering 21 joints and bone connections** - `b5ad3ac` (feat)
3. **Task 3: End-to-end live perception-to-normalization pipeline integration** - `e596361` (feat)

## Files Created/Modified

- `frontend/public/models/hand_landmarker.task` - Pinned official Google MediaPipe hand tracking model bundle
- `frontend/src/hooks/useHandLandmarker.ts` - React hook managing MediaPipe Tasks Vision JS lifecycle, frame tracking, and memory teardown
- `frontend/src/components/SkeletonOverlay.tsx` - HTML5 canvas overlay rendering 21 joints and 21 bones with distinct hand colors
- `frontend/src/features/normalization.ts` - Exported `computePalmDistance` helper for palm denominator inspection
- `frontend/src/App.tsx` - Main layout connecting webcam, MediaPipe perception, skeleton overlay, boundary alerts, and normalization inspector
- `frontend/src/__tests__/useHandLandmarker.test.ts` - 7 unit tests verifying landmarker creation, monotonic timestamps, and cleanup
- `frontend/src/__tests__/SkeletonOverlay.test.tsx` - 7 component tests verifying 2D canvas drawing calls, connections, and visibility toggle
- `frontend/src/__tests__/perception.test.ts` - 5 integration tests asserting end-to-end perception to normalization flow, presence flags, and privacy
- `package.json` - Added root `test` script running frontend tests
- `.gitignore` - Added `frontend/public/wasm/` to prevent tracking duplicate node_modules WASM binaries

## Decisions Made

- Local Model Asset Pinning: Model bundle `hand_landmarker.task` is stored locally in `frontend/public/models/` and loaded from origin, mitigating T-01-06 and ensuring offline functionality.
- Strictly Monotonic Timestamps: Added timestamp monotonicity guards in `useHandLandmarker.ts` so `performance.now()` duplicates or sub-millisecond callbacks never trigger MediaPipe timestamp crashes (Pitfall 2).
- Mirroring Alignment: Applied CSS `scaleX(-1)` to both video and canvas overlay, keeping raw camera coordinates un-mirrored for detection while naturally mirroring visual graphics for the signer (Pitfall 1).
- Normalization Inspector: Exposes live presence flags, $d_{palm}$ denominator, and origin coordinates in `App.tsx` for immediate visual verification of feature math during development.
- Boundary Alerting: Evaluates landmark coordinates against $[0.05, 0.95]$ boundary thresholds and surfaces non-blocking amber warnings when hands drift off-screen.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] TypeScript strict types in useHandLandmarker test**
- **Found during:** Task 1 (`npm --prefix frontend run build`)
- **Issue:** Mock landmark points were missing `visibility` property required by MediaPipe's `NormalizedLandmark` interface, and unused imports were flagged by strict tsconfig.
- **Fix:** Added `visibility: 1.0` to dummy test landmarks and cleaned unused imports.
- **Files modified:** `frontend/src/__tests__/useHandLandmarker.test.ts`, `frontend/src/hooks/useHandLandmarker.ts`
- **Committed in:** `028c347` (Task 1 commit)

**2. [Rule 3 - Blocking] Vitest case-sensitive test filter matching in perception test**
- **Found during:** Task 3 (`npm --prefix frontend test -- -t "perception" --run`)
- **Issue:** Vitest `-t` filter matched case-sensitively against test describe title; `Perception` in title was skipped when running `-t "perception"`.
- **Fix:** Updated describe title to lowercase `perception to normalization pipeline integration` to match the plan's exact verify command.
- **Files modified:** `frontend/src/__tests__/perception.test.ts`
- **Committed in:** `e596361` (Task 3 commit)

---

**Total deviations:** 2 auto-fixed (both Rule 1/3 test tooling fixes).
**Impact on plan:** None. All acceptance criteria and verification commands passed.

## Known Stubs

None. All perception, skeleton rendering, and normalization inspection features are live and functional.

## Self-Check: PASSED

- All 10 created/modified files confirmed on disk.
- All 3 task commits (`028c347`, `b5ad3ac`, `e596361`) confirmed in git history.
- Full test suite passed: 46 Vitest tests green, 9 Pytest parity tests green.
- Frontend production build (`npm --prefix frontend run build`) succeeded with 0 errors.
