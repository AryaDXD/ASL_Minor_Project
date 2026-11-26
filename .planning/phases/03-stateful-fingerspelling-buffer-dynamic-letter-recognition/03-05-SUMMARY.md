---
phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
plan: "05"
subsystem: frontend-worker
tags: [onnxruntime-web, web-worker, wasm, dynamic-jz, ring-buffer, react-hook, vitest]

# Dependency graph
requires:
  - phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition (03-01, 03-02, 03-03)
    provides: TrajectoryRingBuffer(24, 400), WorkerInMessage extensions, and dynamic_jz.onnx + dynamic_jz_classes.json
provides:
  - Parallel dual-model static MLP + dynamic J/Z GRU ONNX WASM inference worker with `handAnchors` validation and ring-buffer flush arbitration (`frontend/src/workers/inference.worker.ts`)
  - Standby-safe `AlphabetClassifierController` and `useAlphabetClassifier` hook forwarding `handAnchors` and dispatching `RESET_TRAJECTORY` (`frontend/src/hooks/useAlphabetClassifier.ts`)
  - Synchronized Vitest suites for dual-model arbitration and Standby cleanup (`inference.worker.test.ts`, `useAlphabetClassifier.test.ts`)
affects: [03-06, phase-04, phase-06]

# Actuals
actuals:
  tokens: 13414
  tasks: 2
  commits: 2
plan_head_before: ecc7431ad669f9311fd200467638601fc3716feb
plan_head_after: e8d2e660bef4a1baf560aebf15c25fbfc82a32ea

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Atomic dual ONNX session initialization keeping dynamicModelUrl optional for 100% Phase 2 INIT backward compatibility"
    - "Dynamic stroke arbitration gate Math.max(currentThreshold, 0.80) over >= 10 buffered frames with immediate TrajectoryRingBuffer.flush()"
    - "Explicit Standby state reset ({ isReady: false, error: null, result: INITIAL_IDLE_RESULT }) when enabled === false and on hook unmount"

key-files:
  created: []
  modified:
    - frontend/src/workers/inference.worker.ts
    - frontend/src/workers/__tests__/inference.worker.test.ts
    - frontend/src/hooks/useAlphabetClassifier.ts
    - frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts

key-decisions:
  - "D-03/D-04: Run dynamic_jz.onnx in parallel with alphabet_mlp.onnx inside single-thread WASM SIMD worker; override static output with source='dynamic' whenever J or Z clears Math.max(currentThreshold, 0.80) across >= 10 buffered frames and flush TrajectoryRingBuffer immediately."
  - "D-09/D-10: Reset AlphabetClassifierController on main-thread zero-presence transition (!currentResult.isIdle || currentResult.confidence > 0) with RESET_TRAJECTORY, and reset React state on !enabled and effect cleanup."
  - "T-03-09: Reject malformed or non-finite optional handAnchors with an ERROR envelope prior to TrajectoryRingBuffer.push while omitting source on zero-presence idle RESULTs to preserve Phase 2 strict equality tests."

patterns-established:
  - "Dual-model Web Worker arbitration with immediate post-stroke trajectory flushing"
  - "Zero-presence transition guard preventing redundant RESET_TRAJECTORY messages while clearing active, 'nothing', and sub-threshold states"

requirements-completed:
  - ALP-02

# Coverage metadata
coverage:
  - id: D1
    description: "inference.worker.ts loads dynamic_jz.onnx alongside alphabet_mlp.onnx, validates handAnchors, buffers up to 24 frames, overrides static predictions with dynamic J/Z >= max(threshold, 0.80), and flushes ring buffer while preserving Phase 2 compatibility"
    requirement: ALP-02
    verification:
      - kind: unit
        ref: "frontend/src/workers/__tests__/inference.worker.test.ts (13 passed)"
        status: pass
      - kind: unit
        ref: "frontend/src/features/__tests__/alphabetClassifier.test.ts (17 passed)"
        status: pass
    human_judgment: false
  - id: D2
    description: "useAlphabetClassifier forwards handAnchors, dispatches RESET_TRAJECTORY on zero-presence transitions, and cleanly resets React state on enabled=false Standby"
    requirement: ALP-02
    verification:
      - kind: unit
        ref: "frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts (22 passed)"
        status: pass
    human_judgment: false

# Metrics
duration: 4min
completed: 2026-11-26
status: complete
---

# Phase 03 Plan 05: Dual Static/Dynamic Web Worker Inference & Camera-Stop Classifier Standby Reset Summary

**Upgraded `inference.worker.ts` and `useAlphabetClassifier.ts` to run `dynamic_jz.onnx` alongside `alphabet_mlp.onnx` in single-thread WASM SIMD, arbitrate dynamic `'J'`/`'Z'` overrides with immediate ring-buffer flushing, and reset classifier state cleanly on camera Standby.**

## Performance

- **Duration:** 4 min
- **Started:** 2026-11-26T11:28:56Z
- **Completed:** 2026-11-26T11:34:36Z
- **Tasks:** 2 completed (1 tracer, 1 auto)
- **Files modified:** 4 files

## Accomplishments
- Extended `frontend/src/workers/inference.worker.ts` with optional `dynamicModelUrl`/`dynamicClassesUrl` loading, `RESET_TRAJECTORY` handling, `validateHandAnchors` (`Float32Array(8)` finiteness check, `T-03-09`), `TrajectoryRingBuffer(24, 400)` buffering, and `>= 10`-frame dynamic `J`/`Z` override (`>= Math.max(currentThreshold, 0.80)`) with immediate flush (`D-03`, `D-04`).
- Updated `frontend/src/hooks/useAlphabetClassifier.ts` to default `dynamicModelUrl = '/models/dynamic_jz.onnx'` and `dynamicClassesUrl = '/models/dynamic_jz_classes.json'` in the React hook while preserving strict Phase 2 controller compatibility, dispatch `RESET_TRAJECTORY` when leaving active/`'nothing'`/sub-threshold states on zero-presence bypass, and reset React state on `!enabled` and cleanup (`D-09`, `D-10`).
- Expanded `inference.worker.test.ts` (`13 passed`) and `useAlphabetClassifier.test.ts` (`22 passed`), passing all `52` targeted tests and all `164` suite tests cleanly.

## Task Commits

Each task was committed atomically:

1. **Task 1: Dual static/dynamic Web Worker ONNX arbitration and trajectory ring buffer tracer slice** - `4880a52` (feat)
2. **Task 2: Classifier hook handAnchors forwarding, drop-frame backpressure, and camera-stop Standby reset** - `e8d2e66` (feat)

## Files Created/Modified
- `frontend/src/workers/inference.worker.ts` - Dual static MLP + dynamic J/Z GRU WASM inference worker with ring buffer and override arbitration
- `frontend/src/workers/__tests__/inference.worker.test.ts` - Unit tests for dual INIT, `handAnchors` validation, `RESET_TRAJECTORY`, and dynamic J/Z override/flush
- `frontend/src/hooks/useAlphabetClassifier.ts` - `handAnchors` forwarding, `resetTrajectory()`, `reset()`, and `enabled=false` Standby reset
- `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` - Unit tests for `handAnchors`, zero-presence `RESET_TRAJECTORY` transitions, and Standby reset

## Decisions Made
- **Optional dynamic INIT & zero-presence idle compatibility:** Only loaded `dynamicSession` when `dynamicModelUrl` is supplied and omitted `source` on zero-presence idle `RESULT` objects so Phase 2 strict equality assertions pass untouched.
- **Zero-presence transition guard:** Checked `(!this.currentResult.isIdle || this.currentResult.confidence > 0)` in `AlphabetClassifierController.processFrame` to clear `'nothing'` and sub-threshold results on zero-presence without flooding `RESET_TRAJECTORY`.

## Deviations from Plan

None - plan executed as specified (orchestrator committed tasks and metadata due to subagent `.git/` read-only mount).

## Issues Encountered
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Wave 3 is complete (`5/6` Phase 03 plans done); Wave 4 (`03-06`: camera/status UI audit fixes, full `App.tsx` + `ErrorBoundary` dashboard integration, and Phase 3 privacy audit) is now unblocked.

---
*Phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition*
*Completed: 2026-11-26*

## Self-Check: PASSED
