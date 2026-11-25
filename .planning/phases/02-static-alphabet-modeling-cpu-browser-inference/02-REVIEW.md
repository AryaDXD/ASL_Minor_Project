---
phase: 02-static-alphabet-modeling-cpu-browser-inference
reviewed: 2026-11-25T06:50:00Z
depth: standard
files_reviewed: 20
files_reviewed_list:
  - scripts/extract_landmarks.py
  - scripts/train_alphabet.py
  - scripts/export_onnx.py
  - src/asl/models/alphabet_mlp.py
  - tests/test_dataset_extraction.py
  - tests/test_alphabet_model.py
  - tests/test_onnx_export.py
  - frontend/src/types/inference.ts
  - frontend/src/workers/inference.worker.ts
  - frontend/src/workers/__tests__/inference.worker.test.ts
  - frontend/src/features/__tests__/alphabetClassifier.test.ts
  - frontend/src/hooks/useAlphabetClassifier.ts
  - frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts
  - frontend/src/components/LiveAlphabetCard.tsx
  - frontend/src/components/SensitivitySlider.tsx
  - frontend/src/components/LatencyBadge.tsx
  - frontend/src/__tests__/LiveAlphabetCard.test.tsx
  - frontend/src/__tests__/SensitivityControls.test.tsx
  - frontend/src/__tests__/dashboardIntegration.test.tsx
  - frontend/src/App.tsx
findings:
  critical: 2
  warning: 6
  info: 4
  total: 12
  necessity: 1
status: issues_found
---

# Phase 02: Code Review Report

**Reviewed:** 2026-11-25T06:50:00Z  
**Depth:** standard  
**Files Reviewed:** 20  
**Status:** issues_found  

## Summary

The Phase 02 implementation establishes the machine learning training pipeline and client-side WebAssembly inference architecture for static ASL alphabet recognition. The components under review include dataset feature extraction with symmetric hand invariance (`extract_landmarks.py`), PyTorch MLP modeling and early-stopping training (`AlphabetMLP`, `train_alphabet.py`), ONNX Opset 17 export with strict $< 10^{-5}$ numerical parity validation (`export_onnx.py`), single-threaded WASM Web Worker inference execution (`inference.worker.ts`), React custom hook coordination with non-blocking drop-frame backpressure and hardware zero-presence bypass (`useAlphabetClassifier.ts`), and the user-facing recognition dashboard UI (`LiveAlphabetCard`, `SensitivitySlider`, `LatencyBadge`).

While the core WebAssembly execution and numerical parity checks between PyTorch and ONNX Runtime are sound, an adversarial audit identified critical machine-learning data leakage, silent candidate loss in the inference pipeline, and state synchronization issues:

1. **Critical ML Data Leakage**: In `extract_landmarks.py`, synthetic mirror twins (`mirror_normalized_tensor`) are appended prior to performing `train_test_split()`. Empirical verification reveals that **71.6% of test samples in `alphabet_test.npz` have their exact mirrored twins present in `alphabet_train.npz`**, heavily contaminating the reported test accuracy and Macro-F1 score (0.9707) and violating core project reproducibility requirements.
2. **Top-1 Prediction Discarded on Sub-Threshold Signs**: When a prediction is sub-threshold (e.g. 68% confidence against a 70% threshold), `inference.worker.ts` sets `predictedLabel: null` and populates `runnerUps` with indices 1 through 3. As a consequence, the actual top-1 prediction (the sign the user formed) is completely discarded and never displayed in either the main glyph or runner-up cards.
3. **Permanent Error Lockout**: `AlphabetClassifierController` never clears `this.currentError` when successful `RESULT` messages arrive, causing any single transient inference error to permanently lock the UI in an error banner.
4. **Sensitivity Threshold Desynchronization**: Adjusting the sensitivity slider before the Web Worker sends `READY` leaves the Web Worker running with the initial default threshold (0.70) while the controller and UI assume the new threshold is active.
5. **Necessity Finding**: An impossible-state guard (`predictedLabel === 'UNCERTAIN'`) is present in `LiveAlphabetCard.tsx`, guarding against a string value that the inference worker never emits.

---

## Critical Issues

### CR-01: Severe Data Leakage via Synthetic Mirror Augmentation Prior to Train/Val/Test Splitting

**File:** `scripts/extract_landmarks.py:200-222`  
**Issue:** `extract_dataset` generates mirrored twins for every valid source image tensor using `mirror_normalized_tensor(tensor)` and appends both the original and its mirrored twin into `all_features` and `all_labels`. Afterwards, it calls `train_test_split(features_arr, labels_arr, test_size=0.30, stratify=labels_arr)`. Because random splitting is applied across augmented pairs, synthetic twins of the same source images are randomly scattered across train, validation, and test partitions.  

Empirical verification confirms that **3,223 out of 4,500 test samples (71.6%) in `alphabet_test.npz` have their exact mirrored counterpart in `alphabet_train.npz`**. The model memorizes training samples, and because 71.6% of the test partition consists of identical coordinate structures (with inverted X), the reported Macro-F1 (0.9707) and accuracy are heavily contaminated by data leakage. This directly violates project constraints in `PROJECT.md` / `GEMINI.md` ("Reproducibility: Prevent data leakage between train and test sets") and `research/STACK.md` ("Random Train/Test Splitting: Critical methodological error causing massive data leakage").  
**Fix:** Split the dataset into train, validation, and test partitions *before* applying augmentation. Augment only the training partition (or apply mirroring independently within each partition after splitting source samples):

```python
# Partition unique source sample tensors BEFORE augmentation
train_src, temp_src, train_lbl, temp_lbl = train_test_split(
    features_arr, labels_arr, test_size=0.30, random_state=seed, stratify=labels_arr
)
val_src, test_src, val_lbl, test_lbl = train_test_split(
    temp_src, temp_lbl, test_size=0.50, random_state=seed, stratify=temp_lbl
)

def augment_partition(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    aug_x, aug_y = [], []
    for tensor, label in zip(x, y):
        aug_x.append(tensor)
        aug_y.append(label)
        aug_x.append(mirror_normalized_tensor(tensor))
        aug_y.append(label)
    return np.array(aug_x, dtype=np.float32), np.array(aug_y, dtype=np.int64)

train_x, train_y = augment_partition(train_src, train_lbl)
val_x, val_y = augment_partition(val_src, val_lbl)
test_x, test_y = augment_partition(test_src, test_lbl)
```

---

### CR-02: Top-1 Candidate Discarded on Sub-Threshold Predictions, Leaving Incomplete and Misleading Runner-ups

**File:** `frontend/src/workers/inference.worker.ts:69-84, 201-207`  
**Issue:** When the model's top prediction is sub-threshold (e.g., confidence = 0.65 with default threshold = 0.70), `rankCandidates` sets `isIdle = true`. In `handleWorkerMessage`, `predictedLabel` is set to `isIdle ? null : top1.label` (which evaluates to `null`). Meanwhile, `runnerUps` is computed as `indexed.slice(1, 4)` (the 2nd, 3rd, and 4th place candidates).  

Consequently, `top1` (the actual most probable prediction, e.g., 'A' with 65%) is completely discarded and omitted from both `predictedLabel` and `runnerUps`. When `LiveAlphabetCard` renders the "UNCERTAIN" state with "Top Candidates (Runner-ups)", it displays only candidates #2, #3, and #4 (e.g., 'S' 15%, 'E' 10%, 'M' 5%), while the candidate the user actually signed is hidden. Note that in `LiveAlphabetCard.test.tsx:89-98`, the test author manually forged `runnerUps` to include 'A' as runner-up #0, masking this defect in unit testing.  
**Fix:** Retain `top1` information when sub-threshold. Keep `predictedLabel` set to `top1.label` while using `isIdle: true` to indicate uncertainty, or include `top1` in `runnerUps` when `isIdle` is true:

```typescript
// In rankCandidates or handleWorkerMessage:
const runnerUps: RunnerUpCandidate[] = (isIdle && top1.label !== 'nothing'
  ? indexed.slice(0, 3)
  : indexed.slice(1, 4)
).map((c) => ({
  label: c.label,
  probability: Math.round(c.prob * 100) / 100,
}));
```

---

## Warnings

### WR-01: Permanent Error Lockup: Worker Error State Is Never Cleared on Successful Inferences

**File:** `frontend/src/hooks/useAlphabetClassifier.ts:88-107`  
**Issue:** When `msg.type === 'ERROR'` arrives or `handleWorkerError` fires, `this.currentError` is set in `AlphabetClassifierController`. However, when subsequent frames succeed and `msg.type === 'RESULT'` arrives, `this.currentError` is never reset to `null`. As a result, a single transient error (e.g., a momentary ONNX runtime exception or malformed frame) permanently locks `state.error`. Because `LiveAlphabetCard.tsx:76-80` checks `{error ? ... : ...}`, the component permanently renders the red error banner and stops displaying all subsequent successful inferences.  
**Fix:** Reset `this.currentError = null;` inside `handleWorkerMessage` when `msg.type === 'RESULT'` and `msg.type === 'READY'`:

```typescript
    } else if (msg.type === 'READY') {
      this.isReady = true;
      this.currentError = null;
      this.notify();
    } else if (msg.type === 'RESULT') {
      this.isBusy = false;
      this.currentError = null;
      this.currentResult = msg.result;
      this.notify();
    }
```

---

### WR-02: Threshold State Desynchronization Between Main Thread and Web Worker

**File:** `frontend/src/hooks/useAlphabetClassifier.ts:109-118`  
**Issue:** In `AlphabetClassifierController.setThreshold`, message dispatch is guarded by `if (this.worker && this.isReady)`. If `setThreshold` is invoked before the Web Worker sends `READY` (e.g., user moves slider during initialization), `this.isReady` is false, so no `SET_THRESHOLD` message is sent. When `READY` subsequently arrives, the controller never synchronizes `this.currentThreshold` to the worker. Furthermore, `setThreshold` early-returns with `if (this.currentThreshold === threshold) return;`, meaning subsequent calls with the same value will never send `SET_THRESHOLD`. The Web Worker is left running with its initial default threshold (0.70) while the controller and UI assume the new threshold is active.  
**Fix:** In `handleWorkerMessage` for `READY`, send `SET_THRESHOLD` if `this.currentThreshold` differs from the initial value:

```typescript
    if (msg.type === 'READY') {
      this.isReady = true;
      this.currentError = null;
      if (this.worker && this.currentThreshold !== DEFAULT_SENSITIVITY_THRESHOLD) {
        this.worker.postMessage({
          type: 'SET_THRESHOLD',
          threshold: this.currentThreshold,
        } satisfies WorkerInMessage);
      }
      this.notify();
    }
```

---

### WR-03: `MPLCONFIGDIR` Environment Variable Set Too Late in Landmark Extraction Script

**File:** `scripts/extract_landmarks.py:47`  
**Issue:** `os.environ.setdefault("MPLCONFIGDIR", "/tmp")` is located inside `init_worker` on line 47. However, `import mediapipe as mp` is executed at the module top level on line 18. MediaPipe imports `matplotlib` during top-level module load in the main process, before `init_worker` is ever called. In environments with a read-only home directory (such as sandboxes, CI runners, or restricted containers), `matplotlib` attempts to write to `~/.config/matplotlib` and emits noisy warnings or fails.  
**Fix:** Move `os.environ.setdefault("MPLCONFIGDIR", "/tmp")` to the very top of `scripts/extract_landmarks.py` before `import mediapipe`.

---

### WR-04: Unsafe Pickle Deserialization in Dataset Partition Loading

**File:** `scripts/train_alphabet.py:31`  
**Issue:** `load_dataset_partition` calls `np.load(npz_path, allow_pickle=True)`. The `.npz` files contain standard NumPy float arrays for `features` and `labels`, and string arrays for `classes`. None of these require Python object pickling. Using `allow_pickle=True` introduces an unsafe deserialization vulnerability that can lead to arbitrary code execution if an untrusted `.npz` file is provided.  
**Fix:** Remove `allow_pickle=True` (or set `allow_pickle=False`):

```python
    data = np.load(npz_path, allow_pickle=False)
```

---

### WR-05: Hardcoded Class List Bypasses Saved Training Metadata in ONNX Export

**File:** `scripts/export_onnx.py:30, 64-66, 121-124`  
**Issue:** `export_and_verify` defaults to `TARGET_CLASSES` hardcoded from `scripts.extract_landmarks`. It does not accept or read the actual class list saved during model training in `alphabet_mlp_metrics.json` or the training partition. If training was run on a different subset of classes or a modified ordering, `export_onnx.py` will export the model weights from the checkpoint but serialize `TARGET_CLASSES` to `alphabet_classes.json`, leading to silent label misalignment in the frontend.  
**Fix:** Load the canonical class list from `alphabet_mlp_metrics.json` (or the input `.npz` partition) so `alphabet_classes.json` is guaranteed to match the checkpoint.

---

### WR-06: Impossible-state guard — `predictedLabel === 'UNCERTAIN'` in LiveAlphabetCard

**File:** `frontend/src/components/LiveAlphabetCard.tsx:48`  
**Category:** necessity  
**Issue:** `isUncertain` includes the condition `predictedLabel === 'UNCERTAIN'`. However, `predictedLabel` in `ClassificationResult` is typed as `string | null` and is only ever assigned `null` (when idle or sub-threshold) or one of the 25 class names ('A'..'Y', 'nothing'). The string literal `'UNCERTAIN'` is never returned by the worker or defined in the classes list anywhere in the repository. The check guards against a state that cannot occur.  
**Fix:** Remove `predictedLabel === 'UNCERTAIN' ||` from line 48:

```typescript
  // Distinguish empty / zero-presence idle from sub-threshold uncertain
  const isUncertain =
    (isIdle && confidence > 0) ||
    (!isIdle && predictedLabel === null && confidence > 0);
```

---

## Info

### IN-01: Misleading "Initializing WASM Engine..." UI State When Camera Is Idle or Stopped

**File:** `frontend/src/components/LiveAlphabetCard.tsx:81-84`, `frontend/src/App.tsx:66-74`  
**Issue:** When the camera is idle or stopped (`cameraStatus !== 'active'`), `isStreaming` is false, so `useAlphabetClassifier` is passed `enabled: false`. In this state, the worker is never instantiated, and `isReady` remains `false`. However, `LiveAlphabetCard` treats `!isReady` as actively loading: displaying an animated pulsing text "Initializing WASM Engine...". When a user first opens the page or stops the camera, the UI falsely indicates that the engine is stuck loading instead of indicating that the system is waiting for the camera feed.  
**Fix:** Pass camera active/streaming state or differentiate between `loading` and `disabled`/`standby` so `LiveAlphabetCard` displays "Camera Standby" when the stream is not running.

---

### IN-02: Direct Float Equality Check Against Default Sensitivity Threshold

**File:** `frontend/src/components/SensitivitySlider.tsx:55`  
**Issue:** `disabled={disabled || value === DEFAULT_SENSITIVITY_THRESHOLD}` performs exact floating-point equality check (`value === 0.70`). Because the range input increments in steps of `0.05` via `parseFloat`, standard IEEE 754 precision issues (e.g. `0.7000000000000001`) can cause the reset button to remain enabled even when the slider is visually at 70%.  
**Fix:** Use an epsilon check: `Math.abs(value - DEFAULT_SENSITIVITY_THRESHOLD) < 1e-4`.

---

### IN-03: Integer Epoch Cast to Float in Metrics Serialization

**File:** `scripts/train_alphabet.py:140`  
**Issue:** `train_alphabet_model` returns `"best_epoch": float(best_epoch)`. This serializes `best_epoch` as a float (e.g., `15.0`) in `alphabet_mlp_metrics.json` instead of an integer `15`.  
**Fix:** Keep `best_epoch` as an `int`.

---

### IN-04: Missing Test Coverage for Image Feature Extraction Pipeline

**File:** `tests/test_dataset_extraction.py`  
**Issue:** `test_dataset_extraction.py` only tests `mirror_normalized_tensor` and `TARGET_CLASSES`. It has zero unit tests for `extract_features_from_image` or `extract_dataset`, including error cases when MediaPipe returns no landmarks on an active sign, or when images are corrupt.  
**Fix:** Add unit tests with mock MediaPipe results for `extract_features_from_image` to verify that active signs without landmarks return `None` and idle class returns zeros.

---

_Reviewed: 2026-11-25T06:50:00Z_  
_Reviewer: the agent (gsd-code-reviewer)_  
_Depth: standard_  
