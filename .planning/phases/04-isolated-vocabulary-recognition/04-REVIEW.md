---
phase: 04-isolated-vocabulary-recognition
reviewed: 2026-12-10T10:42:00Z
depth: standard
files_reviewed: 21
files_reviewed_list:
  - src/asl/features/clip_resampler.py
  - src/asl/features/__init__.py
  - src/asl/models/wlasl_classifier.py
  - src/asl/models/__init__.py
  - scripts/extract_wlasl_landmarks.py
  - scripts/prepare_wlasl_data.py
  - scripts/train_wlasl.py
  - scripts/export_wlasl_onnx.py
  - frontend/public/models/wlasl100_classes.json
  - frontend/src/types/inference.ts
  - frontend/src/features/clipResampler.ts
  - frontend/src/features/vocabGating.ts
  - frontend/src/workers/inference.worker.ts
  - frontend/src/hooks/usePushToSign.ts
  - frontend/src/hooks/useAlphabetClassifier.ts
  - frontend/src/hooks/useFingerspellingBuffer.ts
  - frontend/src/components/ModeSwitcher.tsx
  - frontend/src/components/PushToSignButton.tsx
  - frontend/src/components/VocabularyCard.tsx
  - frontend/src/components/SensitivitySlider.tsx
  - frontend/src/App.tsx
findings:
  critical: 0
  warning: 5
  info: 3
  total: 8
  necessity: 0
status: issues_found
---

# Phase 04: Code Review Report

**Reviewed:** 2026-12-10T10:42:00Z
**Depth:** standard
**Files Reviewed:** 21
**Status:** issues_found

## Summary

Reviewed all Phase 04 source files across Plan 04-01 (WLASL100 offline pipeline, `WlaslBiGRU`, ONNX Opset 17 export), Plan 04-02 (TypeScript contracts, `clipResampler.ts`, `vocabGating.ts`, `inference.worker.ts`), and Plan 04-03 (`usePushToSign`, `useAlphabetClassifier`, `useFingerspellingBuffer`, Vocabulary UI components, and `App.tsx`).

No critical security vulnerabilities or data-leakage defects were found (`allow_pickle=False`, `weights_only=True`, `GroupShuffleSplit` prior to mirroring, and zero-streaming boundaries are intact). However, there are **5 Warnings** involving UI/worker state-machine deadlocks on error, pointer-leave cancellation of Spacebar recordings, `signer_id: null` handling in dataset extraction, and incomplete scalar validation in `CLASSIFY_CLIP`, plus **3 Info** items.

## Narrative Findings (AI reviewer)

## Warnings

### WR-01: `usePushToSign` deadlocks in `evaluating` on worker error and in `recording` if `prepareClipTrajectory` throws

**File:** `frontend/src/hooks/usePushToSign.ts:139-153,180-185`
**Issue:** `usePushToSign` only transitions `status` from `'evaluating'` back to `'idle'` when `vocabResult` updates (`useEffect` on line 180). If `CLASSIFY_CLIP` fails in the worker with `{ type: 'ERROR' }`, `AlphabetClassifierController` sets `vocabError` without updating `vocabResult`, leaving `PushToSignButton` permanently disabled on `"Classifying Clip…"` until the user stops the camera or switches modes. Additionally, `prepareClipTrajectory(frames, anchors)` on line 139 can throw on non-finite or malformed frames; if it throws, `framesRef.current` is already cleared while `statusRef.current` remains `'recording'`.
**Fix:** Pass `vocabError` into `UsePushToSignOptions` so `useEffect` resets `status` to `'idle'` when `vocabError` changes, and wrap `prepareClipTrajectory` in `try/catch`:
```ts
let trajectory: Float32Array;
try {
  trajectory = prepareClipTrajectory(frames, anchors);
} catch {
  statusRef.current = 'idle';
  setStatus('idle');
  return;
}
```
And in the completion effect:
```ts
useEffect(() => {
  if ((vocabResult || vocabError) && statusRef.current === 'evaluating') {
    statusRef.current = 'idle';
    setStatus('idle');
  }
}, [vocabResult, vocabError]);
```

### WR-02: `PushToSignButton` `onPointerLeave` cancels Spacebar recordings and aborts slight mouse drags

**File:** `frontend/src/components/PushToSignButton.tsx:64-83`
**Issue:** `onPointerLeave` calls `onCancelRecording()` whenever `isRecording` is true, regardless of whether recording was started by pointer or by Spacebar. If a user's cursor happens to rest over the button and moves off while they hold Spacebar, the active Spacebar recording is silently cancelled. For mouse/touch holds, lacking `setPointerCapture` also causes accidental cancellation if the pointer drifts 1px outside the button boundary.
**Fix:** Track pointer-initiated recording and capture the pointer on `onPointerDown` instead of cancelling on `onPointerLeave`:
```tsx
onPointerDown={(e) => {
  if (disabled || isEvaluating) return;
  if (e.button !== 0 && e.pointerType === 'mouse') return;
  e.currentTarget.setPointerCapture(e.pointerId);
  onStartRecording();
}}
onPointerUp={(e) => {
  if (e.currentTarget.hasPointerCapture(e.pointerId)) {
    e.currentTarget.releasePointerCapture(e.pointerId);
  }
  if (isRecording) {
    onStopAndClassify();
  }
}}
```
Remove `onPointerLeave` (or gate it on an active pointer-press ref when pointer capture is unavailable).

### WR-03: `extract_wlasl_landmarks.py` collapses `signer_id: null` instances into `"None"`

**File:** `scripts/extract_wlasl_landmarks.py:222`
**Issue:** `signer_id = str(inst.get("signer_id", f"unknown_{video_id}"))` only uses the fallback when `"signer_id"` is absent from the dictionary. If `WLASL_v0.3.json` contains `"signer_id": null` (or `""`), `inst.get(...)` returns `None`, and `str(None)` evaluates to `"None"`. All such instances are grouped under the same `"None"` signer ID, corrupting signer-independent `GroupShuffleSplit` in `prepare_wlasl_data.py`.
**Fix:**
```python
raw_signer = inst.get("signer_id")
signer_id = (
    str(raw_signer).strip()
    if raw_signer is not None and str(raw_signer).strip() != ""
    else f"unknown_{video_id}"
)
```

### WR-04: `CLASSIFY_CLIP` in `inference.worker.ts` does not validate frame counts or thresholds for finiteness

**File:** `frontend/src/workers/inference.worker.ts:265-311`
**Issue:** `CLASSIFY_CLIP` validates `data.trajectory` (`Float32Array` of length 4480, all finite), but passes `data.recordedFrames`, `data.validHandFrames`, `data.confidenceThreshold`, and `data.entropyThreshold` directly to `evaluateVocabPrediction` without checking `Number.isFinite`. If any of those values is `NaN`, `<` and `>` comparisons in `vocabGating.ts` evaluate to `false` and bypass the 4-gate `Unknown / Other` rejection.
**Fix:** Validate scalar fields before running `vocabSession.run`:
```ts
if (
  !Number.isFinite(data.recordedFrames) ||
  !Number.isFinite(data.validHandFrames) ||
  (data.confidenceThreshold !== undefined && !Number.isFinite(data.confidenceThreshold)) ||
  (data.entropyThreshold !== undefined && !Number.isFinite(data.entropyThreshold))
) {
  postMsg({ type: 'ERROR', error: 'Invalid CLASSIFY_CLIP metadata: non-finite number' });
  return;
}
```

### WR-05: `AlphabetClassifierController.handleWorkerError` does not clear `vocabInitPending` or `isVocabBusy`

**File:** `frontend/src/hooks/useAlphabetClassifier.ts:173-177`
**Issue:** `handleWorkerError` resets `this.isBusy = false`, but leaves `this.vocabInitPending` and `this.isVocabBusy` untouched. If an uncaught worker `ErrorEvent` occurs while `INIT_VOCAB` or `CLASSIFY_CLIP` is in flight, `initVocab()` and `classifyClip()` remain permanently blocked.
**Fix:**
```ts
public handleWorkerError(e: ErrorEvent) {
  this.isBusy = false;
  const msg = e.message || 'Worker runtime error';
  if (this.vocabInitPending || this.isVocabBusy) {
    this.vocabInitPending = false;
    this.isVocabBusy = false;
    this.vocabError = msg;
    this.notifyVocab();
  }
  this.currentError = msg;
  this.notify();
}
```

## Info

### IN-01: `train_wlasl.py` skips finiteness validation when loading `ood_val.npz`

**File:** `scripts/train_wlasl.py:180-183`
**Issue:** `load_wlasl_partition` enforces `np.all(np.isfinite(features_np))`, whereas `ood_val.npz` loading at lines 180-183 does not check `np.all(np.isfinite(ood_np))`, which could silently produce `NaN` OOD calibration metrics.
**Fix:** Add `if not np.all(np.isfinite(ood_np)): raise ValueError(f"Non-finite OOD features in {ood_path}")`.

### IN-02: `vocabGating.ts` compares raw `top1.prob` against `confidenceThreshold` while returning rounded `confidence`

**File:** `frontend/src/features/vocabGating.ts:85,97`
**Issue:** `confidence` is rounded to 2 decimal places (`Math.round(top1.prob * 100) / 100`), while line 97 checks `top1.prob < confidenceThreshold`. A probability of `0.548` displays as `55%` while being rejected at threshold `0.55`, differing from `rankCandidates` in `inference.worker.ts:89` which compares rounded `confidence < threshold`.
**Fix:** Compare `confidence < confidenceThreshold` if UI-displayed percentage parity with `rankCandidates` is desired, or document the raw-probability check.

### IN-03: `extract_wlasl_landmarks.py` builds output paths from unvalidated JSON `gloss` and `video_id`

**File:** `scripts/extract_wlasl_landmarks.py:216-227`
**Issue:** `out_path = output_dir / gloss / f"{video_id}.npz"` uses `gloss` and `video_id` directly from `WLASL_v0.3.json` without checking for path traversal (`..` or `/`).
**Fix:** Verify `out_path.resolve().is_relative_to(output_dir.resolve())` before queueing the task.

---

_Reviewed: 2026-12-10T10:42:00Z_
_Reviewer: the agent (gsd-code-reviewer)_
_Depth: standard_
