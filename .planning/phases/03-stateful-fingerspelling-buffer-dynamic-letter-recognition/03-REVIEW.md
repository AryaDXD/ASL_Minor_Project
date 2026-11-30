---
phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
reviewed: 2026-11-26T11:53:05Z
depth: standard
files_reviewed: 42
files_reviewed_list:
  - frontend/src/App.tsx
  - frontend/src/components/CameraFeed.tsx
  - frontend/src/components/DecoderControls.tsx
  - frontend/src/components/DeviceSelector.tsx
  - frontend/src/components/ErrorBoundary.tsx
  - frontend/src/components/FingerspellingBuffer.tsx
  - frontend/src/components/LatencyBadge.tsx
  - frontend/src/components/LiveAlphabetCard.tsx
  - frontend/src/components/SensitivitySlider.tsx
  - frontend/src/components/StatusAlerts.tsx
  - frontend/src/features/audioCue.ts
  - frontend/src/features/bufferControls.ts
  - frontend/src/features/normalization.ts
  - frontend/src/features/sequenceDecoder.ts
  - frontend/src/features/trajectory.ts
  - frontend/src/hooks/useAlphabetClassifier.ts
  - frontend/src/hooks/useFingerspellingBuffer.ts
  - frontend/src/main.tsx
  - frontend/src/types/inference.ts
  - frontend/src/workers/inference.worker.ts
  - scripts/export_dynamic_onnx.py
  - scripts/prepare_dynamic_data.py
  - scripts/record_dynamic_letters.py
  - scripts/train_dynamic.py
  - src/asl/features/__init__.py
  - src/asl/features/trajectory.py
  - src/asl/models/__init__.py
  - src/asl/models/dynamic_jz.py
  - frontend/src/__tests__/FingerspellingBuffer.test.tsx
  - frontend/src/__tests__/LiveAlphabetCard.test.tsx
  - frontend/src/__tests__/SensitivityControls.test.tsx
  - frontend/src/__tests__/camera.test.tsx
  - frontend/src/__tests__/dashboardIntegration.test.tsx
  - frontend/src/__tests__/privacy.test.ts
  - frontend/src/features/__tests__/bufferControls.test.ts
  - frontend/src/features/__tests__/sequenceDecoder.test.ts
  - frontend/src/features/__tests__/trajectory.test.ts
  - frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts
  - frontend/src/workers/__tests__/inference.worker.test.ts
  - tests/test_dynamic_model.py
  - tests/test_dynamic_onnx_export.py
  - tests/test_trajectory_parity.py
findings:
  critical: 0
  warning: 6
  info: 8
  total: 14
  necessity: 1
status: issues_found
---

# Phase 03: Code Review Report

**Reviewed:** 2026-11-26T11:53:05Z  
**Depth:** standard  
**Files Reviewed:** 42  
**Status:** issues_found  

## Summary

Phase 03 implements the temporal trajectory feature pipeline (`src/asl/features/trajectory.py`, `frontend/src/features/trajectory.ts`), the `DynamicJZGRU` sequence model and leak-free dataset preparation/training/ONNX Opset 17 export pipeline (`scripts/prepare_dynamic_data.py`, `scripts/train_dynamic.py`, `scripts/export_dynamic_onnx.py`, `scripts/record_dynamic_letters.py`), dual-model Web Worker orchestration (`inference.worker.ts`, `useAlphabetClassifier.ts`), the stateful dwell/repeat-guard `SequenceDecoder` (`sequenceDecoder.ts`, `useFingerspellingBuffer.ts`), and the updated React dashboard UI (`App.tsx`, `LiveAlphabetCard.tsx`, `FingerspellingBuffer.tsx`, `DecoderControls.tsx`, `CameraFeed.tsx`, `StatusAlerts.tsx`, `ErrorBoundary.tsx`).

Security, privacy, and numerical parity fundamentals are solid: raw camera frames remain strictly in local browser memory with zero network streaming, `allow_pickle=False` and `weights_only=True` are consistently enforced in data/checkpoint loading, dynamic labels and buffer text are rendered safely as JSX text nodes, and Python/TypeScript trajectory parity and ONNX parity pass within `< 1e-5`. No critical blockers were found, but an adversarial review surfaced 6 warnings and 8 info items:

1. **Edit-Mode Hijacking in Buffer Hook**: `useFingerspellingBuffer` continues decoding and appending recognized letters to `bufferText` while `isEditing` is `true`, corrupting manual `<textarea>` edits if a hand remains in frame.
2. **Premature Repeat-Guard Unlock**: `SequenceDecoder.process` clears `repeatLocked` on `idleFrameCount >= 3` regardless of elapsed time, bypassing the 120ms `RELEASE_GAP_MS` debounce on brief 3-frame (~33–66ms) sub-threshold flickers.
3. **Unchecked Non-Finite Values on Static Tensor Path**: `writeHandSlot` (`normalization.ts`) and `CLASSIFY` (`inference.worker.ts`) lack `Number.isFinite` guards on the 128-float tensor (unlike `handAnchors`). Non-finite coordinates yield `NaN` confidence where `NaN < threshold` evaluates to `false`, emitting `isIdle: false` with `"NaN% Confidence"`.
4. **Stale Clear Confirmation Banner**: `isClearConfirmOpen` stays open showing `"Erase all 0 characters"` when the user empties the buffer via Backspace or inline editing.
5. **`assert` Gates in Production Python Scripts**: `train_dynamic.py` and `export_dynamic_onnx.py` enforce ALP-02 Macro-F1 / FP-rate thresholds, finite-weight checks, and ORT parity checks using bare `assert` statements, which are stripped under `python -O`.
6. **Necessity Finding (`WR-06`)**: `LiveAlphabetCard.tsx` retains two impossible-state guards (`predictedLabel === 'nothing'` and `!isIdle && predictedLabel === null && confidence > 0`) that `inference.worker.ts` and `useAlphabetClassifier.ts` can never emit.

---

## Narrative Findings (AI reviewer)

## Warnings

### WR-01: Live Fingerspelling Commits Append Over Manual Textarea Edits During `isEditing`

**File:** `frontend/src/hooks/useFingerspellingBuffer.ts:133-175`  
**Issue:** When the user enters inline edit mode (`isEditing = true` via "Edit Buffer Text" or clicking the buffer well in `FingerspellingBuffer.tsx:120,142`), `isPaused` remains `false` and `isEditingRef.current` is not checked in the frame-decoding `useEffect`. As a result, `decoder.process(...)` continues executing and calling `setBufferTextState((prev) => prev + committed)` on line 160 whenever a pose dwells or a dynamic stroke completes, appending characters behind the user's cursor while they are manually editing in `<textarea>`.  
**Fix:** Pause decoding and reset the decoder while `isEditing` is `true`, and guard the commit branch with `!isEditingRef.current`:

```typescript
  useEffect(() => {
    if (!isCameraActive || !isClassifierReady || isEditing) {
      decoder.reset();
      lastProcessedResultRef.current = null;
      setDecoderSnapshot({ ...INITIAL_DECODER_SNAPSHOT });
      return;
    }
    // ...
    if (snapshot.committedChar && !isPausedRef.current && !isEditingRef.current) {
      // commit character
    }
  }, [result, isCameraActive, isClassifierReady, isEditing, decoder, audioCue]);
```

---

### WR-02: `idleFrameCount >= 3` Short-Circuits the 120ms `RELEASE_GAP_MS` Repeat-Guard Debounce

**File:** `frontend/src/features/sequenceDecoder.ts:169-172, 188-191`  
**Issue:** In `SequenceDecoder.process`, `repeatLocked` is cleared when `safeNow - this.idleStartMs >= RELEASE_GAP_MS || this.idleFrameCount >= 3`. At 30–60 FPS (16.7–33.3ms per frame), 3 consecutive sub-threshold or `'nothing'` frames span only ~33–66ms—roughly half of `RELEASE_GAP_MS` (`120ms`). A brief 3-frame confidence dip while holding a borderline-confidence static sign (e.g., oscillating near the 70% threshold) therefore unlocks `repeatLocked` prematurely and emits unintended duplicate characters (`"LL"`, `"EE"`), breaking the D-06 non-flooding guarantee.  
**Fix:** Gate release-gap unlocking strictly on elapsed time (`RELEASE_GAP_MS`) and remove `idleFrameCount`:

```typescript
      if (safeNow - this.idleStartMs >= RELEASE_GAP_MS) {
        this.repeatLocked = false;
        this.voteWindow = [];
      }
```

Apply the same removal of `|| this.idleFrameCount >= 3` on line 188.

---

### WR-03: Missing Finite-Value Validation on Static `tensor` Input Allows `NaN` Confidence and False Active Predictions

**File:** `frontend/src/features/normalization.ts:52-58`, `frontend/src/workers/inference.worker.ts:225-247`  
**Issue:** While `writeHandAnchorSlot` (`normalization.ts:69-72`) and `validateHandAnchors` (`inference.worker.ts:134-146`, T-03-09) explicitly guard against `NaN`/`Infinity`, `writeHandSlot` (`normalization.ts:52-58`) writes `(pt.x - p0.x) * scale` without `Number.isFinite` checks, and `CLASSIFY` (`inference.worker.ts:225-233`) checks only `tensor instanceof Float32Array && tensor.length === 128`. If `tensor` contains any `NaN` or `Infinity` element, `session.run` propagates `NaN` through `softmax` (`inference.worker.ts:30-48`), producing `confidence = NaN`. In `rankCandidates` (`inference.worker.ts:81`), `confidence < threshold` (`NaN < 0.70`) evaluates to `false`, setting `isIdle: false` and emitting `classes[0]` (`"A"`) with `confidence: NaN` (`"NaN% Confidence"` in `LiveAlphabetCard`), which `SequenceDecoder` can commit as a valid character.  
**Fix:** Sanitize coordinates in `writeHandSlot` and reject non-finite `tensor` inputs in `inference.worker.ts` before `isZeroPresence` and `session.run`:

```typescript
// In frontend/src/workers/inference.worker.ts (inside CLASSIFY validation):
    for (let i = 0; i < tensor.length; i++) {
      if (!Number.isFinite(tensor[i])) {
        postMsg({
          type: 'ERROR',
          error: `Invalid tensor input: non-finite value at index ${i}`,
        });
        return;
      }
    }
```

```typescript
// In frontend/src/features/normalization.ts (writeHandSlot):
    target[base] = Number.isFinite(pt.x - p0.x) ? Math.fround((pt.x - p0.x) * scale) : 0;
    target[base + 1] = Number.isFinite(pt.y - p0.y) ? Math.fround((pt.y - p0.y) * scale) : 0;
    target[base + 2] = Number.isFinite(pt.z - p0.z) ? Math.fround((pt.z - p0.z) * scale) : 0;
```

---

### WR-04: Stale Clear Confirmation Banner Remains Open When Buffer Becomes Empty

**File:** `frontend/src/hooks/useFingerspellingBuffer.ts:218-243`  
**Issue:** `requestClear()` unconditionally sets `isClearConfirmOpen = true` even if the buffer is empty, and neither `handleBackspace()` nor `setBufferText()` clears `isClearConfirmOpen` when the buffer becomes empty. If the user opens the Clear Buffer confirmation and then presses Backspace (or deletes all text in edit mode), `Clear Buffer` becomes disabled (`charCount === 0` in `FingerspellingBuffer.tsx:275`) while the confirmation alert stays mounted displaying `"Clear Buffer: Erase all 0 characters from the fingerspelling buffer?"`.  
**Fix:** Guard `requestClear` on non-empty buffer text and close `isClearConfirmOpen` whenever `bufferText` becomes empty:

```typescript
  const setBufferText = useCallback((nextText: string) => {
    setBufferTextState(nextText);
    if (nextText.length === 0) {
      setIsClearConfirmOpen(false);
    }
  }, []);

  const requestClear = useCallback(() => {
    if (!hasTextRef.current) return;
    setIsClearConfirmOpen(true);
  }, []);

  const handleBackspace = useCallback(() => {
    setBufferTextState((prev) => {
      const next = backspaceChar(prev);
      if (next.length === 0) {
        setIsClearConfirmOpen(false);
      }
      return next;
    });
  }, []);
```

---

### WR-05: Production Quality and Parity Gates Enforced via Strippable `assert` Statements

**File:** `scripts/train_dynamic.py:320-333, 400`, `scripts/export_dynamic_onnx.py:147`  
**Issue:** `evaluate_dynamic_model` (`scripts/train_dynamic.py:320-333`) enforces the ALP-02 `macro_f1 >= 0.90` and false-positive `< 0.02` thresholds via bare `assert` statements, `run_training_pipeline` (`scripts/train_dynamic.py:400`) checks finite parameters before `torch.save` via `assert`, and `export_dynamic_and_verify` (`scripts/export_dynamic_onnx.py:147`) checks `< 1e-5` ORT parity via `assert`. Executing Python with `-O` (`PYTHONOPTIMIZE=1`) strips all `assert` statements, silently disabling these validation gates (unlike earlier checks in both scripts that raise `ValueError`).  
**Fix:** Replace bare `assert` statements in both scripts with explicit `if ...: raise ValueError(...)` / `RuntimeError(...)` checks:

```python
    if macro_f1 < min_macro_f1:
        raise ValueError(
            f"ALP-02 VIOLATION: Macro-F1 is {macro_f1:.4f}, below threshold {min_macro_f1}"
        )
    if non_dynamic_fp_rate >= max_non_dynamic_fp_rate:
        raise ValueError(
            f"ALP-02 VIOLATION: Non-Dynamic FP rate {non_dynamic_fp_rate:.4f} >= {max_non_dynamic_fp_rate}"
        )
```

---

### WR-06: Impossible-state guards — `predictedLabel === 'nothing'` and `(!isIdle && predictedLabel === null && confidence > 0)` in `LiveAlphabetCard`

**File:** `frontend/src/components/LiveAlphabetCard.tsx:65, 77`  
**Category:** necessity  
**Issue:** `isRestingNothing` checks `predictedLabel === 'nothing'` (line 65) and `isUncertain` checks `(!isIdle && predictedLabel === null && confidence > 0)` (line 77). Neither state can occur in this stack: `App.tsx:96,337` supplies `result` exclusively from `useAlphabetClassifier`, which only produces `INITIAL_IDLE_RESULT` (`predictedLabel: null, isIdle: true`, `useAlphabetClassifier.ts:25-31`) or `RESULT` messages from `inference.worker.ts`. In `inference.worker.ts:81,371`, `isIdle = top1.label === 'nothing' || confidence < threshold` and `predictedLabel = isIdle ? null : top1.label` (while dynamic predictions at `354-357` emit `'J'`/`'Z'` with `isIdle: false`). Thus `predictedLabel` is never `'nothing'`, and `!isIdle` always guarantees `predictedLabel !== null`.  
**Fix:** Remove the unreachable conditions from `LiveAlphabetCard.tsx`:

```typescript
  const isRestingNothing =
    !isStandby &&
    !hasError &&
    isReady &&
    isIdle &&
    confidence > 0 &&
    (runnerUps.length === 0 || runnerUps[0].probability < confidence - 1e-6);

  const isUncertain =
    !isStandby &&
    !hasError &&
    isReady &&
    !isRestingNothing &&
    isIdle &&
    confidence > 0;
```

---

## Info

### IN-01: Stale `latencyMs` and `fps` Displayed in `LatencyBadge` During Error and Loading States

**File:** `frontend/src/components/LiveAlphabetCard.tsx:149-153`  
**Issue:** `LatencyBadge` receives `isIdle={isStandby || isPureIdle}` and `fps={isStandby || isPureIdle ? 0 : fps}`. Because `isPureIdle` requires `isReady && !hasError` (lines 80-86), a worker error following an active prediction leaves stale `latencyMs` and `fps` values rendered next to the `"Inference Engine Offline"` banner.  
**Fix:** Pass `isIdle={isStandby || isPureIdle || hasError || isLoading}` and `fps={isStandby || isPureIdle || hasError || isLoading ? 0 : fps}`.

---

### IN-02: `togglePause` Leaves Stale `isRepeatGuarded` in `decoderSnapshot` Until Next Frame

**File:** `frontend/src/hooks/useFingerspellingBuffer.ts:194-202`  
**Issue:** When pausing capture, `togglePause()` preserves `...prev` and clears only `candidateLabel`, `ghostLabel`, `dwellProgress`, and `committedChar`. If `isRepeatGuarded` was `true` when paused, `LiveAlphabetCard` continues displaying `"Repeat Guard: Release or slide slightly to repeat"` until a new `ClassificationResult` triggers the decoding effect.  
**Fix:** Call `setDecoderSnapshot({ ...INITIAL_DECODER_SNAPSHOT })` when `nextPaused` is `true`.

---

### IN-03: Lateral Bounce Repeat-Guard Unlock Does Not Verify Matching Hand Slot

**File:** `frontend/src/features/sequenceDecoder.ts:49-74, 257-271`  
**Issue:** `extractActiveAnchor` always prefers the Right slot (`handAnchors[4..7]`) over the Left slot (`handAnchors[0..3]`). If a left-handed signer commits a letter from the Left slot (`anchorAtCommit`) and their Right hand subsequently enters the frame, `currentAnchor` switches to the Right wrist and `dSlide` measures distance between the Right wrist and the Left commit position, prematurely unlocking `repeatLocked`.  
**Fix:** Record `slot: 'left' | 'right'` on `WristAnchor` and require `currentAnchor.slot === this.anchorAtCommit.slot` before evaluating `dSlide >= LATERAL_BOUNCE_THRESHOLD`.

---

### IN-04: `export_dynamic_onnx.py` Ignores Saved `hidden_dim` Metadata in `dynamic_jz_metrics.json`

**File:** `scripts/export_dynamic_onnx.py:77-97`  
**Issue:** `train_dynamic.py:413` writes `"hidden_dim": model.hidden_dim` to `dynamic_jz_metrics.json`, but `export_dynamic_and_verify` reads only `"classes"` and constructs `DynamicJZGRU` with the hardcoded default `hidden_dim=64`. Exporting a checkpoint trained with a different hidden size will fail in `load_state_dict`.  
**Fix:** Read `hidden_dim = int(saved_metrics.get("hidden_dim", DEFAULT_DYNAMIC_HIDDEN_DIM))` when `metrics_path` is present and pass `hidden_dim=hidden_dim` to `DynamicJZGRU(...)`.

---

### IN-05: Unused `last_saved_msg` Variable in `record_dynamic_letters.py`

**File:** `scripts/record_dynamic_letters.py:213, 250`  
**Issue:** `last_saved_msg` is initialized to `""` and assigned `f"Saved {saved_path.name}"` on clip save, but is never rendered in the OpenCV preview overlay or read anywhere else.  
**Fix:** Render `last_saved_msg` on the OpenCV preview banner or remove the dead variable.

---

### IN-06: Two-Signer Recorded Clip Fallback Splits Takes Instead of Signers Across Train/Test

**File:** `scripts/prepare_dynamic_data.py:582-599`  
**Issue:** `_split_recorded_clips_by_group` switches to `(signer_id, take_id)` groups whenever `len(signers) < 3`. When exactly 2 distinct signers exist in `data/raw/dynamic_letters`, grouping by `(signer_id, take_id)` mixes takes from the same signer across `train`, `val`, and `test`, instead of isolating one signer in `train` and the second signer in `test`.  
**Fix:** Handle `len(signers) == 2` by partitioning strictly on `signer_id` (one signer in `train`, the other in `test`) before falling back to `(signer_id, take_id)` for the single-signer case.

---

### IN-07: `dynamicSession` Evaluates Un-Updated Trajectory Buffer When `CLASSIFY` Omits `handAnchors`

**File:** `frontend/src/workers/inference.worker.ts:281-289`  
**Issue:** When `CLASSIFY` is called with `data.handAnchors === undefined`, `trajectoryBuffer.push(...)` is skipped on line 281, yet lines 285-298 still invoke `dynamicSession.run` if `trajectoryBuffer.getActiveCount() >= 10` from earlier anchored frames, re-evaluating a stale trajectory window.  
**Fix:** Gate lines 285-298 on `data.handAnchors !== undefined && dynamicSession !== null && ...`.

---

### IN-08: Rolling FPS Timestamp Buffer Not Cleared on Pure Idle Transition in `App.tsx`

**File:** `frontend/src/App.tsx:113-115`  
**Issue:** When `alphabetResult.isIdle && alphabetResult.latencyMs === 0`, the FPS tracking `useEffect` returns early without resetting `frameTimestampsRef.current` or `currentFps`. If a hand leaves and re-enters within 1 second, stale pre-idle timestamps remain in the 1-second window and slightly inflate the initial FPS count.  
**Fix:** Clear `frameTimestampsRef.current = []` and call `setCurrentFps(0)` before returning on line 114.

---

_Reviewed: 2026-11-26T11:53:05Z_  
_Reviewer: the agent (gsd-code-reviewer)_  
_Depth: standard_  
