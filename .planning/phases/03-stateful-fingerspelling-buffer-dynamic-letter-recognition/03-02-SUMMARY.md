---
phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
plan: "02"
subsystem: frontend-decoder
tags: [typescript, sequence-decoder, react-hook, web-audio, shortcuts, vitest]

# Dependency graph
requires:
  - phase: 02-static-alphabet-modeling-cpu-browser-inference
    provides: ClassificationResult, WorkerInMessage, and useAlphabetClassifier listener pattern
provides:
  - Backward-compatible Phase 3 TypeScript inference/decoder contracts (`frontend/src/types/inference.ts`)
  - Pure TypeScript `SequenceDecoder` with `Fast`/`Balanced`/`Deliberate` presets, double-letter release/bounce repeat guard, and 500ms dynamic `J`/`Z` suppression (`frontend/src/features/sequenceDecoder.ts`)
  - Focus-guarded buffer controls (`frontend/src/features/bufferControls.ts`) and opt-in `< 40ms` Web Audio commit click (`frontend/src/features/audioCue.ts`)
  - `useFingerspellingBuffer` React hook coordinating decoder commits, 400ms commit pulse, sound toggle unlock, and Standby preservation of `bufferText` (`frontend/src/hooks/useFingerspellingBuffer.ts`)
affects: [03-04, 03-05, 03-06, phase-04, phase-05]

# Actuals
actuals:
  tokens: 13594
  tasks: 3
  commits: 3
plan_head_before: c2e6e04cf910e8c09dd00294bea92d301189c5fe
plan_head_after: 87e7de2608635515b230c1e93154608828661693

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Wall-clock temporal majority voting with preset dwell, refractory cooldown, and clamped [0, 1] dwellProgress"
    - "Two-path double-letter unlock (>= 120ms / 3-frame idle release gap or post-cooldown >= 0.35 * d_palm lateral slide)"
    - "Strict activeElement focus guard disabling global shortcuts across INPUT/TEXTAREA/SELECT/BUTTON/contentEditable and edit mode"
    - "Ref-backed handAnchors + ClassificationResult reference deduplication preventing stale re-processing"

key-files:
  created:
    - frontend/src/features/sequenceDecoder.ts
    - frontend/src/features/bufferControls.ts
    - frontend/src/features/audioCue.ts
    - frontend/src/hooks/useFingerspellingBuffer.ts
    - frontend/src/features/__tests__/sequenceDecoder.test.ts
    - frontend/src/features/__tests__/bufferControls.test.ts
  modified:
    - frontend/src/types/inference.ts

key-decisions:
  - "D-05/BUF-01: Apply float32 margin (`dSlide + 1e-6 >= LATERAL_BOUNCE_THRESHOLD`) in SequenceDecoder so exact `0.35 * d_palm` lateral bounces stored in Float32Array unlock reliably while `0.34 * d_palm` remains locked."
  - "D-06/BUF-01: Evaluate single-idle-notification release gap (`nowMs - idleStartMs >= RELEASE_GAP_MS || idleFrameCount >= 3`) on idle-to-active transition before checking `repeatLocked`, flushing pre-gap votes cleanly."
  - "D-08/T-03-04: Synthesize `< 40ms` (`0.038s`) triangle click via `CommitAudioCue` guarded in `try/catch` and unlock `AudioContext` strictly on synchronous `false -> true` transitions inside `toggleSound()`."

patterns-established:
  - "Pure TypeScript SequenceDecoder decoupled from React/DOM APIs for sub-50ms deterministic timing tests"
  - "Standby-safe hook separation resetting decoder preview state on `!isCameraActive` while preserving `bufferText` untouched (D-09)"

requirements-completed:
  - BUF-01
  - BUF-02
  - BUF-03

# Coverage metadata
coverage:
  - id: D1
    description: "SequenceDecoder enforces Fast/Balanced/Deliberate presets, majority voting, tie rejection, double-letter release/lateral-bounce guard, and instant J/Z commit with 500ms I/D suppression"
    requirement: BUF-01
    verification:
      - kind: unit
        ref: "frontend/src/features/__tests__/sequenceDecoder.test.ts (14 passed)"
        status: pass
    human_judgment: false
  - id: D2
    description: "SequenceDecoder outputs candidateLabel/ghostLabel previews and clamped [0, 1] dwellProgress without silent autocorrect"
    requirement: BUF-02
    verification:
      - kind: unit
        ref: "frontend/src/features/__tests__/sequenceDecoder.test.ts (14 passed)"
        status: pass
    human_judgment: false
  - id: D3
    description: "Buffer controls, focus-guarded keyboard shortcuts, opt-in Web Audio cue, and useFingerspellingBuffer preserve bufferText across camera stop and unlock audio only on gesture enable"
    requirement: BUF-03
    verification:
      - kind: unit
        ref: "frontend/src/features/__tests__/bufferControls.test.ts (11 passed)"
        status: pass
    human_judgment: false

# Metrics
duration: 8min
completed: 2026-11-26
status: complete
---

# Phase 03 Plan 02: Stateful SequenceDecoder, Buffer Controls & Opt-In Web Audio Cue Summary

**Extended backward-compatible Phase 3 TypeScript contracts and implemented the pure TypeScript `SequenceDecoder` (`Fast`/`Balanced`/`Deliberate` presets, lateral-bounce double-letter guard, instant `J`/`Z` with `500ms` `'I'`/`'D'` suppression), focus-guarded buffer shortcuts, opt-in `< 40ms` `CommitAudioCue`, and `useFingerspellingBuffer` hook.**

## Performance

- **Duration:** 8 min
- **Started:** 2026-11-26T05:19:53Z
- **Completed:** 2026-11-26T05:28:10Z
- **Tasks:** 3 completed (1 tracer, 2 auto)
- **Files modified:** 7 files (6 created, 1 modified)

## Accomplishments
- Extended `frontend/src/types/inference.ts` with `PredictionSource`, optional `source`, `dynamicModelUrl`/`dynamicClassesUrl`, `handAnchors`, `{ type: 'RESET_TRAJECTORY' }`, `SPEED_PRESETS`, `LATERAL_BOUNCE_THRESHOLD`, `DYNAMIC_SUPPRESSION_MS`, `RELEASE_GAP_MS`, and `DecoderSnapshot` without breaking Phase 2 contracts.
- Built `frontend/src/features/sequenceDecoder.ts` (zero React/DOM imports) supporting `Fast`/`Balanced`/`Deliberate` presets, wall-clock majority voting, idle release-gap + lateral-bounce double-letter unlocking, instant `J`/`Z` commits with `500ms` `'I'`/`'D'` suppression, and `setPaused(true)` clearing, verified by 14 unit tests in `sequenceDecoder.test.ts`.
- Built `frontend/src/features/bufferControls.ts`, `frontend/src/features/audioCue.ts`, and `frontend/src/hooks/useFingerspellingBuffer.ts` with strict `INPUT`/`TEXTAREA`/`SELECT`/`BUTTON`/`isContentEditable` shortcut guards, synchronous `toggleSound()` audio unlock, `400ms` commit pulse, and `bufferText` Standby preservation (`D-09`), verified by 11 tests in `bufferControls.test.ts`.

## Task Commits

Each task was committed atomically:

1. **Task 1: Shared inference/decoder TypeScript contracts and SequenceDecoder Balanced tracer slice** - `d35e067` (feat)
2. **Task 2: Speed presets, double-letter lateral-bounce repeat guard, and 500ms I/D suppression** - `197980b` (feat)
3. **Task 3: Buffer controls, focus-guarded keyboard shortcuts, opt-in Web Audio cue, and useFingerspellingBuffer hook** - `87e7de2` (feat)

## Files Created/Modified
- `frontend/src/types/inference.ts` - Phase 3 worker message extensions, `SPEED_PRESETS`, `DecoderSnapshot`, and threshold constants
- `frontend/src/features/sequenceDecoder.ts` - Pure TypeScript `SequenceDecoder` and `INITIAL_DECODER_SNAPSHOT`
- `frontend/src/features/bufferControls.ts` - `insertSpace`, `backspaceChar`, and focus-guarded `resolveBufferShortcut`
- `frontend/src/features/audioCue.ts` - Opt-in `< 40ms` Web Audio API `CommitAudioCue` with silent fallback
- `frontend/src/hooks/useFingerspellingBuffer.ts` - React buffer coordinator hook and `shouldProcessResultUpdate` deduplicator
- `frontend/src/features/__tests__/sequenceDecoder.test.ts` - 14 deterministic unit tests for presets, boundaries, repeat lock, bounce unlock, and J/Z suppression
- `frontend/src/features/__tests__/bufferControls.test.ts` - 11 unit tests for buffer actions, focus guards, audio unlock, and hook Standby preservation

## Decisions Made
- **Float32 precision margin on lateral bounce:** Added `1e-6` tolerance (`dSlide + 1e-6 >= LATERAL_BOUNCE_THRESHOLD`) in `sequenceDecoder.ts` so exact `0.35 * d_palm` positions stored in `Float32Array` unlock reliably without falsely unlocking `0.34 * d_palm`.
- **Single-idle-notification release gap exit:** Evaluated `nowMs - idleStartMs >= RELEASE_GAP_MS || idleFrameCount >= 3` on idle-to-active transition prior to checking `repeatLocked`, ensuring single-notification idle exits unlock double letters cleanly.
- **Synchronous gesture audio unlock:** Lazily instantiate `CommitAudioCue` and call `unlock()` synchronously inside `toggleSound()` on `false -> true` transitions only.
- **Dual action type export:** Exported `BufferShortcutAction` alongside alias `BufferAction` in `bufferControls.ts` for full contract alignment.

## Deviations from Plan

- **Task 1/Task 2 commit grouping & orchestrator close-out:** Because Task 2 expanded `sequenceDecoder.ts` and `sequenceDecoder.test.ts` created in Task 1, Task 1 commit (`d35e067`) captures `frontend/src/types/inference.ts` and Task 2 commit (`197980b`) captures `sequenceDecoder.ts` + `sequenceDecoder.test.ts`, while the orchestrator committed tasks and metadata due to the subagent sandbox `.git/` read-only mount.

## Issues Encountered
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Wave 1 (`03-01` and `03-02`) is complete; `03-03` (`DynamicJZGRU` training/export) and `03-04` (`FingerspellingBuffer`, `DecoderControls`, `ErrorBoundary`, and UI polish) are now unblocked.

---
*Phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition*
*Completed: 2026-11-26*

## Self-Check: PASSED
