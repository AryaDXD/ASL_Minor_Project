---
phase: 01-camera-ingestion-landmark-perception-normalization-pipeline
reviewed: 2026-11-24T15:35:00Z
depth: standard
files_reviewed: 18
files_reviewed_list:
  - frontend/src/features/normalization.ts
  - src/asl/features/normalization.py
  - frontend/src/hooks/useWebcam.ts
  - frontend/src/components/CameraFeed.tsx
  - frontend/src/components/DeviceSelector.tsx
  - frontend/src/components/StatusAlerts.tsx
  - frontend/src/hooks/useHandLandmarker.ts
  - frontend/src/components/SkeletonOverlay.tsx
  - frontend/src/App.tsx
  - frontend/src/types/landmarks.ts
  - tests/test_normalization_parity.py
  - frontend/src/features/__tests__/normalization.test.ts
  - frontend/src/__tests__/camera.test.tsx
  - frontend/src/__tests__/privacy.test.ts
  - frontend/src/__tests__/SkeletonOverlay.test.tsx
  - frontend/src/__tests__/useHandLandmarker.test.ts
  - frontend/src/__tests__/perception.test.ts
  - tests/fixtures/normalization_golden.json
findings:
  critical: 2
  warning: 5
  info: 3
  total: 10
  necessity: 1
status: issues_found
---

# Phase 01: Code Review Report

**Reviewed:** 2026-11-24T15:35:00Z  
**Depth:** standard  
**Files Reviewed:** 18  
**Status:** issues_found  

## Summary

The Phase 01 implementation delivers the foundational client-side camera ingestion, MediaPipe Tasks Vision hand perception, and the 128-float mathematical normalization pipeline with zero outbound video streaming. The core mathematical transformations (wrist centering, rigid palm scaling by middle MCP $d_{\text{palm}}$, and slot mapping) demonstrate strong parity against golden test fixtures.

However, an adversarial audit revealed critical gaps in asynchronous hardware lifecycle management and edge-case handling across language boundaries:
1. **Python `normalization.py` crashes on nullable fields**: Passing `score=None` or `landmarks=None` raises an unhandled `TypeError`, whereas TypeScript handles it cleanly.
2. **Camera track hardware leak on unmount**: `useWebcam` lacks an unmount / cancellation guard across `getUserMedia()`. If unmounted while hardware initialization is pending, active video tracks continue streaming indefinitely in the browser with the webcam LED light active.
3. **TypeScript score defaulting logic bug**: Omitting `score` causes higher-confidence hands to be overwritten by lower-confidence detections, diverging from Python's selection behavior.
4. **Stale perception artifacts on feed stop**: `detectionResult` is not cleared when tracking stops, causing frozen skeletons and "Present [1.0]" indicators to persist in the UI while the camera is offline.
5. **Necessity & performance defect**: Redundant synchronous `getBoundingClientRect()` layout reflows occur on every frame inside the skeleton overlay render loop despite existing window resize listeners.

---

## Critical Issues

### CR-01: Unhandled `None` in Python `normalization.py` causes fatal `TypeError` crash

**File:** `src/asl/features/normalization.py:30-41`  
**Issue:** `_get_score(hand)` invokes `float(hand.get("score", 1.0))` on dict inputs and `float(getattr(hand, "score", 1.0))` on objects. If an input dictionary contains an explicit `{"score": None}`, `dict.get("score", 1.0)` returns `None`, causing `float(None)` to raise `TypeError: float() argument must be a string or a real number, not 'NoneType'`. Similarly, `_get_landmarks(hand)` returns `hand.get("landmarks", [])`; if `"landmarks": None` is passed, `len(landmarks)` at line 99 crashes with `TypeError: object of type 'NoneType' has no len()`.  
In contrast, TypeScript's `normalization.ts` handles null/undefined gracefully (`hand.score ?? 1.0` and `!hand.landmarks`).

**Fix:**
Guard against explicit `None` values before converting to float or checking length:
```python
def _get_score(hand: Any) -> float:
    """Extract detection score from dict or object safely defaulting None to 1.0."""
    val = hand.get("score") if isinstance(hand, dict) else getattr(hand, "score", None)
    return float(val) if val is not None else 1.0


def _get_landmarks(hand: Any) -> List[Any]:
    """Extract landmarks list from dict or object safely defaulting None to empty list."""
    val = hand.get("landmarks") if isinstance(hand, dict) else getattr(hand, "landmarks", None)
    return val if val is not None else []
```

---

### CR-02: Camera hardware leak and unmounted state update when `useWebcam` unmounts during `getUserMedia`

**File:** `frontend/src/hooks/useWebcam.ts:103-127, 204-210`  
**Issue:** `startCamera()` is an async operation awaiting `navigator.mediaDevices.getUserMedia(constraints)`. While `useEffect` defines a local `let mounted = true;` (line 186), this variable is out of scope for `startCamera()`, and `useWebcam` maintains no cancellation or mounted ref.  
If the component unmounts or the user navigates away while camera permissions or hardware initialization are pending:
1. The unmount cleanup (lines 204-210) executes `stopTracks()`, but `activeStreamRef.current` does not yet hold the new stream.
2. When `getUserMedia` resolves, line 105 sets `activeStreamRef.current = mediaStream` and calls `setStream(mediaStream)` and `setCameraStatus('active')` on an unmounted component.
3. The newly opened hardware tracks on `mediaStream` are never stopped. The user's camera hardware LED remains permanently active, leaking camera capture and violating privacy constraints.

**Fix:**
Introduce a persistent `isMountedRef` and abort/stop any media streams received after unmount or cancellation:
```typescript
// Inside useWebcam hook:
const isMountedRef = useRef<boolean>(true);

useEffect(() => {
  isMountedRef.current = true;
  return () => {
    isMountedRef.current = false;
  };
}, []);

// Inside startCamera:
try {
  const mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
  
  if (!isMountedRef.current) {
    mediaStream.getTracks().forEach((track) => track.stop());
    return;
  }
  
  activeStreamRef.current = mediaStream;
  setStream(mediaStream);
  setCameraStatus('active');
  // ...
```

---

## Warnings

### WR-01: TypeScript score defaulting logic bug allows lower-confidence hand to overwrite default hand

**File:** `frontend/src/features/normalization.ts:46-55`  
**Issue:** In `normalizeFrame`, `const score = hand.score ?? 1.0;` defaults missing scores to 1.0. When the first hand has no score, `bestLeft` is set to it, but `bestLeft.score` remains `undefined`. When a subsequent hand arrives with `score: 0.5`, the conditional:
```typescript
if (!bestLeft || score > (bestLeft.score ?? 0))
```
evaluates `0.5 > 0` as `true` because `bestLeft.score` defaults to `0` instead of `1.0`. The lower-confidence hand (0.5) erroneously replaces the default-confidence hand (1.0). In Python, `_get_score(best_left)` returns 1.0, rejecting the lower-confidence hand.

**Fix:**
Ensure fallback score comparison matches the 1.0 default:
```typescript
    const score = hand.score ?? 1.0;
    if (hand.handedness === 'Left') {
      if (!bestLeft || score > (bestLeft.score ?? 1.0)) {
        bestLeft = hand;
      }
    } else if (hand.handedness === 'Right') {
      if (!bestRight || score > (bestRight.score ?? 1.0)) {
        bestRight = hand;
      }
    }
```

---

### WR-02: Stale detection state, ghost skeleton, and active presence flags persist when camera is stopped

**File:** `frontend/src/hooks/useHandLandmarker.ts:230-241` & `frontend/src/App.tsx:46-63`  
**Issue:** When the webcam is stopped via `stopCamera()` or encounters an error, `enabled` becomes `false` in `useHandLandmarker`, calling `stopTracking()`. However, `stopTracking()` only cancels the animation frame callback; it does not clear `detectionResult`.  
As a result:
- `detectionResult` retains the last detected hand indefinitely.
- `SkeletonOverlay` continues drawing the skeleton over the empty camera container.
- `App.tsx` continues computing `normalizedTensor` with active hand presence (`tensor[63] = 1.0` or `tensor[127] = 1.0`).
- The UI Inspector displays hands as "Present [1.0]" when the camera is completely stopped or offline.

**Fix:**
Reset `detectionResult` to `null` in `stopTracking()`:
```typescript
  const stopTracking = useCallback(() => {
    isTrackingActiveRef.current = false;
    setDetectionResult(null);
    if (frameCallbackIdRef.current !== null && videoRef?.current) {
      const video = videoRef.current;
      if (typeof video.cancelVideoFrameCallback === 'function') {
        video.cancelVideoFrameCallback(frameCallbackIdRef.current);
      } else if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(frameCallbackIdRef.current);
      }
      frameCallbackIdRef.current = null;
    }
  }, [videoRef]);
```

---

### WR-03: Unpinned `@latest` version in CDN fallback in `useHandLandmarker`

**File:** `frontend/src/hooks/useHandLandmarker.ts:111-114`  
**Issue:** In `initializeLandmarker()`, if local WASM path resolution fails, the hook catches the error and attempts to load WASM binaries from:
`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm`  
Using `@latest` introduces non-deterministic runtime behavior and breaks version compatibility when Google releases future breaking versions of `@mediapipe/tasks-vision`. The local npm dependency is pinned to `^0.10.14`.

**Fix:**
Pin the exact version in the fallback URL matching `package.json`:
```typescript
vision = await FilesetResolver.forVisionTasks(
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
);
```

---

### WR-04: Impossible-state guard — redundant synchronous `getBoundingClientRect()` layout reflow in `SkeletonOverlay` draw loop

**File:** `frontend/src/components/SkeletonOverlay.tsx:74-82`  
**Category:** necessity  
**Issue:** The subtype is `already-defended-elsewhere`. The canvas buffer dimensions are already observed and synchronized in the first `useEffect` (`syncDimensions` on mount and `window` resize event, lines 44-63). Re-executing `canvas.getBoundingClientRect()` and checking dimension mutation inside the drawing `useEffect` (lines 74-82) on every single video frame (at 30–60 FPS) forces synchronous layout recalculations in the browser for an invariant already maintained by the window resize handler.

**Fix:**
Remove lines 74-82 from the draw `useEffect`, letting the dimension sync effect handle canvas sizing:
```typescript
  // Draw skeleton bones and joints on detection updates
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Always clear canvas before redrawing
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    // ...
```

---

### WR-05: `object-cover` video cropping causes skeleton overlay misregistration on widescreen cameras

**File:** `frontend/src/components/CameraFeed.tsx:40` & `frontend/src/components/SkeletonOverlay.tsx:119, 127`  
**Issue:** `CameraFeed` renders `<video className="w-full h-full object-cover ...">` inside a container constrained to `aspect-[4/3]` in `App.tsx`. MediaPipe outputs normalized landmarks `[0.0, 1.0]` spanning the entire native camera frame (e.g. 16:9 1280x720). When `object-cover` crops the video horizontally to fit 4:3, `SkeletonOverlay` maps `start.x * canvas.width` directly across the uncropped canvas. This causes skeleton bones and joint dots to be visibly displaced from the user's actual fingers on any widescreen webcam.

**Fix:**
Ensure video and canvas share the same aspect ratio or coordinate transform. Use `object-contain` or dynamically adapt the container aspect ratio to match the active stream's aspect ratio (`video.videoWidth / video.videoHeight`).

---

## Info

### IN-01: Empty DOM container rendered with accessibility role when camera is idle

**File:** `frontend/src/components/StatusAlerts.tsx:20-22`  
**Issue:** When `status === 'idle'`, the early return `if (status === 'active' && !handNearEdge) return null;` evaluates to `false`. The component renders an empty `<div className="status-alerts-container pointer-events-none absolute inset-x-0 top-3 flex flex-col items-center space-y-2 z-20 px-4" data-testid="status-alerts" role="status" aria-live="polite"></div>` without any child alerts.  
**Fix:**
Return `null` when `status === 'idle'`:
```typescript
if ((status === 'active' && !handNearEdge) || status === 'idle') {
  return null;
}
```

---

### IN-02: `DeviceSelector` value mismatch when `selectedDeviceId` is not in `devices`

**File:** `frontend/src/components/DeviceSelector.tsx:34`  
**Issue:** `value={selectedDeviceId || (devices[0]?.deviceId ?? '')}` does not check whether `selectedDeviceId` exists in `devices`. If a camera is unplugged, `selectedDeviceId` will not match any `<option>`, causing React console warnings for unmatched select values.  
**Fix:**
Validate that `selectedDeviceId` is present in `devices` before assigning it to the select `value`:
```typescript
const isSelectedValid = devices.some((d) => d.deviceId === selectedDeviceId);
const selectValue = isSelectedValid ? selectedDeviceId : (devices[0]?.deviceId ?? '');
```

---

### IN-03: Tautological assertions in `SkeletonOverlay.test.tsx` reimplement drawing logic

**File:** `frontend/src/__tests__/SkeletonOverlay.test.tsx:86-126, 150-170`  
**Issue:** Tests `'draws 21 bone lines and 21 joint arcs onto 2D canvas context when hand detected'` and `'clears canvas and skips bone/joint rendering when visible is false'` do not render `<SkeletonOverlay />`. Instead, they copy and paste the drawing loop and an `if (visible)` condition directly into the test function. The actual component's `useEffect` logic is never exercised by these tests.  
**Fix:**
Mount `<SkeletonOverlay />` using React Testing Library with a mocked 2D canvas context to test the real component effect lifecycle.

---

_Reviewed: 2026-11-24T15:35:00Z_  
_Reviewer: the agent (gsd-code-reviewer)_  
_Depth: standard_