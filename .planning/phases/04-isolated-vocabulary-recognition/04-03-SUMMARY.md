---
phase: 04-isolated-vocabulary-recognition
plan: 03
subsystem: frontend-vocabulary-ui
tags: [react, typescript, push-to-sign, wlasl100, wasm, vitest, privacy]

requires:
  - phase: 04-isolated-vocabulary-recognition
    plan: 01
    provides: "ONNX Opset 17 wlasl100_classifier.onnx and wlasl100_classes.json assets"
  - phase: 04-isolated-vocabulary-recognition
    plan: 02
    provides: "clipResampler.ts, vocabGating.ts, and lazy INIT_VOCAB/CLASSIFY_CLIP handlers in inference.worker.ts"
provides:
  - "usePushToSign Hold-to-Sign hook (Spacebar + pointer press-and-hold, MIN_CLIP_FRAMES=6, MAX_CLIP_FRAMES=120, blur/mode-switch cancellation)"
  - "Shared worker vocabulary dispatch (initVocab, classifyClip, vocabReady, vocabError, vocabResult, pauseAlphabetInference) in useAlphabetClassifier.ts"
  - "Fingerspelling keyboard isolation (isKeyboardEnabled) in useFingerspellingBuffer.ts"
  - "ModeSwitcher, PushToSignButton, VocabularyCard, and parameterized SensitivitySlider UI components"
  - "Unified Fingerspelling + Vocabulary workspace integration in App.tsx and expanded zero-streaming audit in privacy.test.ts"
affects: [05-llm-interpretation]

actuals:
  tokens: 28426
  tasks: 3
  commits: 0
plan_head_before: c7500b5bb2598c7571aa56f966a36196f09d4630
plan_head_after: c7500b5bb2598c7571aa56f966a36196f09d4630

tech-stack:
  added: []
  patterns:
    - "Shared single inference.worker.ts with pauseAlphabetInference gate when Vocabulary mode is active"
    - "Hold-to-Sign Spacebar + pointer state machine with local MIN_CLIP_FRAMES=6 / validHandFrames gating prior to worker dispatch"
    - "Parameterized SensitivitySlider supporting Fingerspelling (0.50-0.90) and Vocabulary (0.35-0.85) thresholds"

key-files:
  created:
    - frontend/src/hooks/usePushToSign.ts
    - frontend/src/components/ModeSwitcher.tsx
    - frontend/src/components/PushToSignButton.tsx
    - frontend/src/components/VocabularyCard.tsx
    - frontend/src/hooks/__tests__/usePushToSign.test.ts
    - frontend/src/__tests__/vocabularyMode.test.tsx
  modified:
    - frontend/src/hooks/useAlphabetClassifier.ts
    - frontend/src/hooks/useFingerspellingBuffer.ts
    - frontend/src/components/SensitivitySlider.tsx
    - frontend/src/App.tsx
    - frontend/src/__tests__/privacy.test.ts

key-decisions:
  - "Kept onStateChange payload unchanged in AlphabetClassifierController and added separate onVocabStateChange callback to preserve backward compatibility with existing unit tests"
  - "Lazy-initialized INIT_VOCAB only when camera is streaming, worker is READY, and recognitionMode === 'vocabulary'"

patterns-established:
  - "ModeSwitcher owns recognitionMode at top of right column while preserving Fingerspelling bufferText intact across switches"

requirements-completed: [SGN-01, SGN-02, SGN-03, DEP-03]

coverage:
  - id: D1
    description: "Hold-to-Sign hook (usePushToSign), shared worker vocab dispatch, and Fingerspelling keyboard isolation"
    requirement: "SGN-02"
    verification:
      - kind: unit
        ref: "frontend/src/hooks/__tests__/usePushToSign.test.ts"
        status: pass
    human_judgment: false
  - id: D2
    description: "ModeSwitcher, PushToSignButton, VocabularyCard, and parameterized SensitivitySlider UI components"
    requirement: "SGN-01"
    verification:
      - kind: unit
        ref: "frontend/src/__tests__/vocabularyMode.test.tsx"
        status: pass
    human_judgment: false
  - id: D3
    description: "Unknown / Other rejection badge, human-readable reasons, and recent gloss chips with Clear Glosses confirmation"
    requirement: "SGN-03"
    verification:
      - kind: unit
        ref: "frontend/src/__tests__/vocabularyMode.test.tsx"
        status: pass
    human_judgment: false
  - id: D4
    description: "Zero-streaming privacy enforcement across all Phase 4 frontend modules"
    requirement: "DEP-03"
    verification:
      - kind: unit
        ref: "frontend/src/__tests__/privacy.test.ts"
        status: pass
    human_judgment: false

duration: 6min
completed: 2026-12-10
status: complete
---

# Phase 4 Plan 03: Vocabulary UI, Push-to-Sign, & App Integration Summary

**Hold-to-Sign Spacebar/pointer recording hook (`usePushToSign`), shared WASM worker vocabulary dispatch, `ModeSwitcher`/`PushToSignButton`/`VocabularyCard` UI, `App.tsx` integration, and zero-streaming privacy verification**

## Performance

- **Duration:** 6 min
- **Started:** 2026-12-10T10:30:49Z
- **Completed:** 2026-12-10T10:36:33Z
- **Tasks:** 3
- **Files modified:** 11

## Accomplishments
- Implemented `usePushToSign.ts` with focus-guarded Spacebar hold-to-sign, pointer press-and-hold, `MAX_CLIP_FRAMES = 120` auto-stop, `window.blur` and `enabled=false` cancellation, and local `MIN_CLIP_FRAMES = 6` / `insufficient_hands` rejection without invoking the worker (`SGN-02`, `T-04-06`).
- Extended `useAlphabetClassifier.ts` with `pauseAlphabetInference`, `initVocab`, `classifyClip`, `clearVocabResult`, `vocabReady`, `vocabError`, and `vocabResult` on the shared single `inference.worker.ts` instance, and added `isKeyboardEnabled` to `useFingerspellingBuffer.ts` so `bufferText` stays preserved across mode switches.
- Built `ModeSwitcher.tsx`, `PushToSignButton.tsx`, `VocabularyCard.tsx`, and parameterized `SensitivitySlider.tsx` strictly adhering to `04-UI-SPEC.md` (4px grid, 4 font sizes, 2 weights, exact Copywriting Contract, escaped JSX text nodes `T-04-07`).
- Integrated `ModeSwitcher` and the Vocabulary stack into `App.tsx`, expanded `privacy.test.ts` to audit all new Phase 4 frontend modules (`DEP-03`, `T-04-08`), and verified full-stack tests (`207/207` Vitest, `tsc --noEmit`, `vite build`, `63/63` pytest).

## Task Commits

Changes are implemented and verified on disk; git commits could not be created from the subagent sandbox because `.git/index.lock` is mounted read-only (`Read-only file system`). Parent orchestrator should commit the explicit files per task.

## Files Created/Modified
- `frontend/src/hooks/usePushToSign.ts` - Hold-to-Sign state machine, Spacebar/blur/disabled lifecycle, and local short/no-hand gating
- `frontend/src/hooks/useAlphabetClassifier.ts` - Shared worker `INIT_VOCAB`/`CLASSIFY_CLIP` dispatch and `pauseAlphabetInference`
- `frontend/src/hooks/useFingerspellingBuffer.ts` - `isKeyboardEnabled` option isolating Spacebar/shortcuts in Vocabulary mode
- `frontend/src/hooks/__tests__/usePushToSign.test.ts` - 5 unit tests covering Spacebar hold/release, focus guards, `MIN_CLIP_FRAMES`/`MAX_CLIP_FRAMES`, blur/disabled cancel, shared worker dispatch, and keyboard isolation
- `frontend/src/components/ModeSwitcher.tsx` - Segmented `Fingerspelling` | `Vocabulary` mode toggle
- `frontend/src/components/PushToSignButton.tsx` - Tactile Hold-to-Sign button with `h-2` duration bar and `tabular-nums` frame counter
- `frontend/src/components/VocabularyCard.tsx` - WLASL100 gloss stage, `Unknown / Other` badge + reason, Top-3 runner-ups, `LatencyBadge`, and recent gloss chips with `Clear Glosses` confirmation
- `frontend/src/components/SensitivitySlider.tsx` - Parameterized `min`, `max`, `defaultValue`, `label`, and `id` props preserving Fingerspelling defaults
- `frontend/src/App.tsx` - Unified Fingerspelling + Vocabulary workspace integration
- `frontend/src/__tests__/vocabularyMode.test.tsx` - 9 unit/integration tests for Phase 4 UI components and `App` integration
- `frontend/src/__tests__/privacy.test.ts` - Expanded `filesToAudit` with all 6 new Phase 4 frontend modules

## Decisions Made
- Added a separate `onVocabStateChange` callback on `AlphabetClassifierController` rather than altering the `onStateChange` payload shape, preserving exact equality assertions in `useAlphabetClassifier.test.ts`.
- Lazy-initialized `initVocab()` in `App.tsx` only when `isStreaming && isClassifierReady && recognitionMode === 'vocabulary' && !vocabReady`.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Removed 3 unused TypeScript imports flagged by `tsc --noEmit`**
- **Found during:** Task 3 (`tsc -p frontend/tsconfig.json --noEmit`)
- **Issue:** Unused `React` in `vocabularyMode.test.tsx`, unused `beforeEach` in `usePushToSign.test.ts`, and unused `VocabClassificationResult` import in `useAlphabetClassifier.ts`.
- **Fix:** Removed unused imports and referenced `VocabClassificationResult` directly in `useAlphabetClassifier.ts`.
- **Files modified:** `frontend/src/__tests__/vocabularyMode.test.tsx`, `frontend/src/hooks/__tests__/usePushToSign.test.ts`, `frontend/src/hooks/useAlphabetClassifier.ts`
- **Verification:** Re-ran `vitest --run` (207/207), `tsc --noEmit` (0 errors), and `vite build` (exit 0).

---

**Total deviations:** 1 auto-fixed (Rule 1 - unused imports)
**Impact on plan:** Clean TypeScript compilation with zero scope creep.

## Issues Encountered
- `.git/index.lock` is read-only inside the subagent sandbox (`fatal: Unable to create '/home/rouqh/asl3/.git/index.lock': Read-only file system`), so commits are left for the parent orchestrator to execute.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Phase 4 (`Isolated Vocabulary Recognition`) implementation is complete and verified across Python (`63/63`) and Frontend (`207/207`, `tsc`, `vite build`), ready for Phase 5 (`LLM Interpretation`).

## Self-Check: PASSED
- All 11 created/modified files verified on disk.
- Full frontend Vitest suite: 20 files, 207/207 passed (including `usePushToSign.test.ts`, `vocabularyMode.test.tsx`, `privacy.test.ts`, `dashboardIntegration.test.tsx`, `SensitivityControls.test.tsx`, `useAlphabetClassifier.test.ts`).
- `tsc -p frontend/tsconfig.json --noEmit` exited 0.
- `npm --prefix /home/rouqh/asl3/frontend run build` exited 0.
- `/home/rouqh/asl3/.venv/bin/pytest` passed 63/63 tests.

---
*Phase: 04-isolated-vocabulary-recognition*
*Completed: 2026-12-10*
