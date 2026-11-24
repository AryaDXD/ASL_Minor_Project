# Phase 01: Camera Ingestion, Landmark Perception & Normalization Pipeline - Pattern Map

**Mapped:** 2026-11-24  
**Files analyzed:** 19  
**Analogs found:** 0 / 19 (Greenfield Initial Bootstrap — All files reference authoritative tracked specifications in `.planning/research/ARCHITECTURE.md` and `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md`)

---

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `tests/fixtures/normalization_golden.json` | test / fixture | file-I/O | None (Greenfield reference vector fixture) | spec-reference |
| `src/asl/__init__.py` | config / package entry | request-response | None (Greenfield Python package) | spec-reference |
| `src/asl/features/__init__.py` | config / package entry | request-response | None (Greenfield Python subpackage) | spec-reference |
| `src/asl/features/normalization.py` | utility / service | transform | None (Greenfield Python ML utility) | spec-reference |
| `tests/test_normalization_parity.py` | test | batch | None (Greenfield Pytest suite) | spec-reference |
| `frontend/package.json` | config | file-I/O | None (Greenfield npm project configuration) | spec-reference |
| `frontend/vite.config.ts` | config | request-response | None (Greenfield Vite bundler configuration) | spec-reference |
| `frontend/vitest.config.ts` | config | request-response | None (Greenfield Vitest configuration) | spec-reference |
| `frontend/tsconfig.json` | config | request-response | None (Greenfield TypeScript configuration) | spec-reference |
| `frontend/src/types/landmarks.ts` | model / types | transform | None (Greenfield landmark schema contract) | spec-reference |
| `frontend/src/features/normalization.ts` | utility / service | transform | None (Greenfield client normalization service) | spec-reference |
| `frontend/src/features/__tests__/normalization.test.ts` | test | batch | None (Greenfield Vitest parity test) | spec-reference |
| `frontend/src/hooks/useWebcam.ts` | hook | streaming | None (Greenfield MediaDevices camera hook) | spec-reference |
| `frontend/src/hooks/useHandLandmarker.ts` | hook | streaming | None (Greenfield MediaPipe Tasks Vision loop) | spec-reference |
| `frontend/src/components/CameraFeed.tsx` | component | streaming | None (Greenfield mirrored video preview) | spec-reference |
| `frontend/src/components/DeviceSelector.tsx` | component | event-driven | None (Greenfield camera selection dropdown) | spec-reference |
| `frontend/src/components/SkeletonOverlay.tsx` | component | streaming | None (Greenfield landmark canvas overlay) | spec-reference |
| `frontend/src/components/StatusAlerts.tsx` | component | event-driven | None (Greenfield non-blocking visual badges) | spec-reference |
| `frontend/src/App.tsx` | component | event-driven | None (Greenfield main inspection layout) | spec-reference |
| `frontend/src/main.tsx` | component / entry | request-response | None (Greenfield React DOM root) | spec-reference |
| `frontend/src/index.css` | config / styling | request-response | None (Greenfield Tailwind CSS entry) | spec-reference |
| `package.json` | config / script | request-response | None (Greenfield root parity orchestration) | spec-reference |

---

## Pattern Assignments

### 1. `src/asl/features/normalization.py` (utility / service, transform)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 451–510) and `.planning/research/ARCHITECTURE.md` (lines 273–332)

**Imports pattern:**
```python
from typing import List, Dict, Any, Optional
import numpy as np
```

**Guard / Boundary pattern:**
Division-by-zero clamping on degenerate or zero-length palm vectors:
```python
# Clamp denominator to prevent division-by-zero NaN/Inf (RESEARCH.md lines 499-500, 600-604)
d_palm = float(np.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9))
scale = 1.0 / d_palm if d_palm > 1e-6 else 1.0
```

**Core Transform pattern (D-01 through D-04):**
```python
POINTS_PER_HAND = 21
FLOATS_PER_HAND = 64
FEATURE_VECTOR_SIZE = 128  # Slot 0: Left Hand (0..63), Slot 1: Right Hand (64..127)

def normalize_frame(hands: List[Dict[str, Any]]) -> np.ndarray:
    tensor = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    best_left: Optional[Dict[str, Any]] = None
    best_right: Optional[Dict[str, Any]] = None

    for hand in hands:
        landmarks = hand.get("landmarks", [])
        if len(landmarks) != POINTS_PER_HAND:
            continue
        score = hand.get("score", 1.0)
        handedness = hand.get("handedness")
        if handedness == "Left":
            if best_left is None or score > best_left.get("score", 0.0):
                best_left = hand
        elif handedness == "Right":
            if best_right is None or score > best_right.get("score", 0.0):
                best_right = hand

    if best_left is not None:
        _write_hand_slot(tensor, 0, best_left["landmarks"])
    if best_right is not None:
        _write_hand_slot(tensor, FLOATS_PER_HAND, best_right["landmarks"])

    return tensor

def _write_hand_slot(tensor: np.ndarray, offset: int, landmarks: List[Dict[str, float]]) -> None:
    p0 = landmarks[0]
    p9 = landmarks[9]

    dx9 = p9["x"] - p0["x"]
    dy9 = p9["y"] - p0["y"]
    dz9 = p9["z"] - p0["z"]

    d_palm = float(np.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9))
    scale = 1.0 / d_palm if d_palm > 1e-6 else 1.0

    for i in range(POINTS_PER_HAND):
        pt = landmarks[i]
        base = offset + i * 3
        # Interleaved [x, y, z] flattened coordinates (D-01)
        tensor[base]     = np.float32((pt["x"] - p0["x"]) * scale)
        tensor[base + 1] = np.float32((pt["y"] - p0["y"]) * scale)
        tensor[base + 2] = np.float32((pt["z"] - p0["z"]) * scale)

    # Explicit presence flag at hand slot index 63 (D-02, D-03)
    tensor[offset + 63] = np.float32(1.0)
```

**Testing pattern:** Tested via `tests/test_normalization_parity.py` against golden fixtures.

---

### 2. `frontend/src/features/normalization.ts` (utility / service, transform)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 379–450)

**Imports pattern:**
```typescript
import type { HandDetection, LandmarkPoint } from '../types/landmarks';
```

**Guard / Boundary pattern:**
Float32 precision enforcement and degenerate palm distance handling:
```typescript
// Enforce single-precision 32-bit floats matching NumPy np.float32 exactly
const scale = dPalm > 1e-6 ? 1.0 / dPalm : 1.0;
target[base]     = Math.fround((pt.x - p0.x) * scale);
target[base + 1] = Math.fround((pt.y - p0.y) * scale);
target[base + 2] = Math.fround((pt.z - p0.z) * scale);
```

**Core Transform pattern (D-01 through D-04):**
```typescript
export const FEATURE_VECTOR_SIZE = 128;
export const FLOATS_PER_HAND = 64;
const POINTS_PER_HAND = 21;
const FLOATS_PER_COORDINATE = 3;

export function normalizeFrame(hands: HandDetection[]): Float32Array {
  const tensor = new Float32Array(FEATURE_VECTOR_SIZE);

  let bestLeft: HandDetection | null = null;
  let bestRight: HandDetection | null = null;

  for (const hand of hands) {
    if (!hand.landmarks || hand.landmarks.length !== POINTS_PER_HAND) continue;
    const score = hand.score ?? 1.0;
    if (hand.handedness === 'Left') {
      if (!bestLeft || score > (bestLeft.score ?? 0)) bestLeft = hand;
    } else if (hand.handedness === 'Right') {
      if (!bestRight || score > (bestRight.score ?? 0)) bestRight = hand;
    }
  }

  if (bestLeft) {
    writeHandSlot(tensor, 0, bestLeft.landmarks);
  }
  if (bestRight) {
    writeHandSlot(tensor, FLOATS_PER_HAND, bestRight.landmarks);
  }

  return tensor;
}

function writeHandSlot(target: Float32Array, offset: number, points: LandmarkPoint[]): void {
  const p0 = points[0];
  const p9 = points[9];

  const dx9 = p9.x - p0.x;
  const dy9 = p9.y - p0.y;
  const dz9 = p9.z - p0.z;

  const dPalm = Math.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9);
  const scale = dPalm > 1e-6 ? 1.0 / dPalm : 1.0;

  for (let i = 0; i < POINTS_PER_HAND; i++) {
    const pt = points[i];
    const base = offset + i * FLOATS_PER_COORDINATE;
    target[base]     = Math.fround((pt.x - p0.x) * scale);
    target[base + 1] = Math.fround((pt.y - p0.y) * scale);
    target[base + 2] = Math.fround((pt.z - p0.z) * scale);
  }

  target[offset + 63] = 1.0; // Binary presence flag (D-02, D-03)
}
```

---

### 3. `tests/fixtures/normalization_golden.json` (test / fixture, file-I/O)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 518–560) and `01-CONTEXT.md` (lines 21–26)

**Structure pattern (D-05, D-06, D-07):**
```json
{
  "version": "1.0",
  "tolerance": 1e-5,
  "cases": [
    {
      "name": "right_hand_canonical",
      "description": "Single right hand centered with standard palm distance",
      "input": [
        {
          "handedness": "Right",
          "score": 0.98,
          "landmarks": [
            { "x": 0.5, "y": 0.8, "z": 0.0 },
            { "x": 0.45, "y": 0.75, "z": -0.02 },
            { "x": 0.42, "y": 0.70, "z": -0.03 }
          ]
        }
      ],
      "expected_output": [ 0.0, 0.0 ]
    },
    {
      "name": "zero_hands_absent",
      "description": "Zero hand detection yields 128 zero-filled floats",
      "input": [],
      "expected_output": [ 0.0 ]
    },
    {
      "name": "both_hands_present",
      "description": "Left and Right hands populated in slots 0 and 1",
      "input": [],
      "expected_output": [ 0.0 ]
    },
    {
      "name": "clenched_fist_stability",
      "description": "Clenched fist where finger tips are near wrist but palm bone d_palm remains invariant",
      "input": [],
      "expected_output": [ 0.0 ]
    }
  ]
}
```

---

### 4. `tests/test_normalization_parity.py` (test, batch)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 233–242, 668–675)

**Imports & Test Structure:**
```python
import json
from pathlib import Path
import pytest
import numpy as np
from asl.features.normalization import normalize_frame, FEATURE_VECTOR_SIZE

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "normalization_golden.json"

@pytest.fixture
def golden_data():
    with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def test_golden_vector_parity(golden_data):
    tolerance = golden_data.get("tolerance", 1e-5)
    for case in golden_data["cases"]:
        output = normalize_frame(case["input"])
        expected = np.array(case["expected_output"], dtype=np.float32)
        assert output.shape == (FEATURE_VECTOR_SIZE,)
        np.testing.assert_allclose(
            output,
            expected,
            atol=tolerance,
            err_msg=f"Failed golden parity on case: {case['name']}"
        )
```

---

### 5. `frontend/src/features/__tests__/normalization.test.ts` (test, batch)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 234–242, 673)

**Imports & Vitest Structure:**
```typescript
import { describe, it, expect } from 'vitest';
import { normalizeFrame, FEATURE_VECTOR_SIZE } from '../normalization';
import goldenData from '../../../../tests/fixtures/normalization_golden.json';
import type { HandDetection } from '../../types/landmarks';

describe('TypeScript Normalization Parity Rig', () => {
  const tolerance = goldenData.tolerance || 1e-5;

  goldenData.cases.forEach((testCase) => {
    it(`matches golden reference: ${testCase.name}`, () => {
      const output = normalizeFrame(testCase.input as HandDetection[]);
      expect(output.length).toBe(FEATURE_VECTOR_SIZE);

      const expected = testCase.expected_output;
      for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        const diff = Math.abs(output[i] - expected[i]);
        expect(diff).toBeLessThanOrEqual(tolerance);
      }
    });
  });
});
```

---

### 6. `frontend/src/hooks/useWebcam.ts` (hook, streaming)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 47–49, 183–192, 580, 610–614)

**Core Hook pattern:**
```typescript
import { useState, useEffect, useRef, useCallback } from 'react';

export interface UseWebcamOptions {
  idealWidth?: number;
  idealHeight?: number;
  idealFps?: number;
}

export function useWebcam(options: UseWebcamOptions = {}) {
  const { idealWidth = 640, idealHeight = 480, idealFps = 30 } = options;
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [error, setError] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const streamRef = useRef<MediaStream | null>(null);

  // Resource cleanup helper (RESEARCH.md lines 610-614)
  const stopTracks = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
  }, []);

  const updateDevices = useCallback(async () => {
    try {
      const enumerated = await navigator.mediaDevices.enumerateDevices();
      const videoDevs = enumerated.filter((d) => d.kind === 'videoinput');
      setDevices(videoDevs);
      if (videoDevs.length > 0 && !selectedDeviceId) {
        setSelectedDeviceId(videoDevs[0].deviceId);
      }
    } catch (err) {
      console.error('Failed to enumerate devices', err);
    }
  }, [selectedDeviceId]);

  const startStream = useCallback(async (deviceId?: string) => {
    stopTracks();
    setError(null);
    try {
      const constraints: MediaStreamConstraints = {
        video: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          width: { ideal: idealWidth },
          height: { ideal: idealHeight },
          frameRate: { ideal: idealFps }
        },
        audio: false // Strict privacy: no audio ingestion
      };
      const newStream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = newStream;
      setStream(newStream);
      setIsStreaming(true);

      // Handle track interruption / unplug
      newStream.getVideoTracks()[0].addEventListener('ended', () => {
        setIsStreaming(false);
        setError('Camera disconnected');
      });

      await updateDevices();
    } catch (err: any) {
      setIsStreaming(false);
      if (err.name === 'NotAllowedError') {
        setError('Camera access denied. Please grant permission in browser settings.');
      } else if (err.name === 'NotFoundError') {
        setError('No camera device detected.');
      } else {
        setError(`Camera error: ${err.message || err.name}`);
      }
    }
  }, [idealWidth, idealHeight, idealFps, stopTracks, updateDevices]);

  useEffect(() => {
    startStream(selectedDeviceId || undefined);
    navigator.mediaDevices.addEventListener('devicechange', updateDevices);
    return () => {
      stopTracks();
      navigator.mediaDevices.removeEventListener('devicechange', updateDevices);
    };
  }, [selectedDeviceId, startStream, stopTracks, updateDevices]);

  return {
    stream,
    devices,
    selectedDeviceId,
    setSelectedDeviceId,
    error,
    isStreaming,
    restartStream: () => startStream(selectedDeviceId)
  };
}
```

---

### 7. `frontend/src/hooks/useHandLandmarker.ts` (hook, streaming / event-driven)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 307–370, 595–599)

**Core Hook pattern:**
```typescript
import { useEffect, useRef, useState, useCallback } from 'react';
import { FilesetResolver, HandLandmarker, type HandLandmarkerResult } from '@mediapipe/tasks-vision';

export function useHandLandmarker(videoRef: React.RefObject<HTMLVideoElement | null>) {
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const lastTimestampRef = useRef<number>(-1);
  const [isReady, setIsReady] = useState(false);
  const [detectionResult, setDetectionResult] = useState<HandLandmarkerResult | null>(null);

  useEffect(() => {
    let active = true;
    async function init() {
      // Offline/Local WASM files loaded from public/wasm (RESEARCH.md lines 320, 648-656)
      const vision = await FilesetResolver.forVisionTasks('/wasm');
      if (!active) return;
      const landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/hand_landmarker.task',
          delegate: 'CPU', // Universal consumer laptop compatibility
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      if (!active) {
        landmarker.close();
        return;
      }
      landmarkerRef.current = landmarker;
      setIsReady(true);
    }
    init();
    return () => {
      active = false;
      landmarkerRef.current?.close();
    };
  }, []);

  const processFrame = useCallback(() => {
    const video = videoRef.current;
    if (!video || !landmarkerRef.current || video.readyState < 2) return;

    let now = performance.now();
    // Pitfall 2 mitigation: Guard against non-monotonic timestamp crashes (RESEARCH.md lines 352-356, 595-599)
    if (now <= lastTimestampRef.current) {
      now = lastTimestampRef.current + 1;
    }
    lastTimestampRef.current = now;

    const result = landmarkerRef.current.detectForVideo(video, now);
    setDetectionResult(result);

    // Frame synchronization with hardware refresh rate (RESEARCH.md lines 361-365, 581)
    if ('requestVideoFrameCallback' in video) {
      video.requestVideoFrameCallback(processFrame);
    } else {
      requestAnimationFrame(processFrame);
    }
  }, [videoRef]);

  return { isReady, detectionResult, startTracking: processFrame };
}
```

---

### 8. `frontend/src/components/CameraFeed.tsx` (component, streaming)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 183–186, 589–594)

**Core Layout & Mirroring pattern:**
```tsx
import React, { useEffect, useRef } from 'react';

interface CameraFeedProps {
  stream: MediaStream | null;
  children?: React.ReactNode;
}

export const CameraFeed: React.FC<CameraFeedProps> = ({ stream, children }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
      videoRef.current.play().catch((err) => console.error('Video play failed:', err));
    }
  }, [stream]);

  return (
    // Pitfall 1 mitigation: CSS transform: scaleX(-1) applied to parent wrapper
    // Both video and canvas overlay mirror together; raw pixel coordinates stay intact.
    <div className="relative w-full max-w-2xl aspect-[4/3] bg-black rounded-xl overflow-hidden shadow-lg transform -scale-x-100">
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className="w-full h-full object-cover"
      />
      {children}
    </div>
  );
};
```

---

### 9. `frontend/src/components/SkeletonOverlay.tsx` (component, streaming / transform)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 51, 204–208, 578–580)

**Overlay Drawing pattern:**
```tsx
import React, { useEffect, useRef } from 'react';
import { DrawingUtils, HandLandmarker, type HandLandmarkerResult } from '@mediapipe/tasks-vision';

interface SkeletonOverlayProps {
  result: HandLandmarkerResult | null;
  visible: boolean;
}

export const SkeletonOverlay: React.FC<SkeletonOverlayProps> = ({ result, visible }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!visible || !result || !result.landmarks) return;

    const drawingUtils = new DrawingUtils(ctx);
    for (const landmarks of result.landmarks) {
      // Draw skeleton connections
      drawingUtils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
        color: '#00FF00',
        lineWidth: 3
      });
      // Draw joint landmarks
      drawingUtils.drawLandmarks(landmarks, {
        color: '#FF0000',
        lineWidth: 1,
        radius: 4
      });
    }
  }, [result, visible]);

  if (!visible) return null;

  return (
    <canvas
      ref={canvasRef}
      width={640}
      height={480}
      className="absolute inset-0 w-full h-full pointer-events-none"
    />
  );
};
```

---

### 10. `frontend/src/components/StatusAlerts.tsx` (component, event-driven)

**Specification Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 49, 76–77, 277)

**Alert & Boundary Detection pattern:**
```tsx
import React from 'react';
import type { HandLandmarkerResult } from '@mediapipe/tasks-vision';

interface StatusAlertsProps {
  cameraError: string | null;
  result: HandLandmarkerResult | null;
}

export const StatusAlerts: React.FC<StatusAlertsProps> = ({ cameraError, result }) => {
  const handsCount = result?.landmarks?.length ?? 0;

  // Hand framing boundary check: x, y in [0.05, 0.95] (CAM-03)
  const isPartiallyOutOfFrame = React.useMemo(() => {
    if (!result?.landmarks) return false;
    for (const hand of result.landmarks) {
      for (const pt of hand) {
        if (pt.x < 0.05 || pt.x > 0.95 || pt.y < 0.05 || pt.y > 0.95) {
          return true;
        }
      }
    }
    return false;
  }, [result]);

  return (
    <div className="flex flex-col gap-2 pointer-events-none">
      {cameraError && (
        <div className="bg-red-600/90 text-white text-sm px-3 py-1.5 rounded-md shadow">
          {cameraError}
        </div>
      )}
      {handsCount > 0 && (
        <div className="bg-emerald-600/90 text-white text-xs px-2.5 py-1 rounded-md shadow">
          Hands detected: {handsCount}
        </div>
      )}
      {isPartiallyOutOfFrame && (
        <div className="bg-amber-600/90 text-white text-xs px-2.5 py-1 rounded-md shadow">
          Warning: Hand partially out of frame
        </div>
      )}
    </div>
  );
};
```

---

## Shared Patterns

### 1. Privacy Boundary Gate (DEP-03)
**Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-CONTEXT.md` (lines 49, 62) and `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 54, 711–718)  
**Apply to:** All client components, hooks, and services (`useWebcam.ts`, `useHandLandmarker.ts`, `CameraFeed.tsx`)  
**Specification:**
- Video frames remain strictly inside local browser memory.
- No `fetch`, `XMLHttpRequest`, `WebSocket`, or `WebRTC` transmission of raw video frames or canvas image data.
- Unit and security tests (`frontend/src/__tests__/privacy.test.ts`) assert that zero image/video data leaves the client.

### 2. Numerical Parity & Float32 Precision Handling (D-06)
**Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-CONTEXT.md` (lines 22, 63) and `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 441–443, 505–507)  
**Apply to:** `src/asl/features/normalization.py` and `frontend/src/features/normalization.ts`  
**Specification:**
- Python uses `np.float32((coord - wrist) * scale)`.
- TypeScript uses `Math.fround((coord - wrist) * scale)` to force IEEE 754 single-precision float conversion on standard 64-bit JS numbers.
- Parity assertion enforces absolute tolerance $\le 10^{-5}$ across all test cases.

### 3. Hardware Resource Cleanup & Track Teardown
**Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 610–614)  
**Apply to:** `useWebcam.ts` and `useHandLandmarker.ts`  
**Specification:**
- Always invoke `stream.getTracks().forEach(track => track.stop())` on component unmount and device switch.
- Always invoke `landmarkerRef.current?.close()` in useEffect cleanups to release WebAssembly memory pools.

### 4. Monotonically Increasing Timestamp Guard
**Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 352–356, 595–599)  
**Apply to:** Any call to `HandLandmarker.detectForVideo()`  
**Specification:**
```typescript
let now = performance.now();
if (now <= lastTimestampRef.current) {
  now = lastTimestampRef.current + 1;
}
lastTimestampRef.current = now;
```

### 5. Clamping & Degenerate Geometry Protection
**Source:** `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md` (lines 435–437, 500, 600–604)  
**Apply to:** Normalization calculation in Python and TypeScript  
**Specification:**
- Check $d_{palm} = \sqrt{dx_9^2 + dy_9^2 + dz_9^2}$.
- If $d_{palm} \le 10^{-6}$, clamp scale $s = 1.0$ (no-op scaling) to prevent `NaN` or `Infinity`.

---

## No Analog Found

Because Phase 1 is the initial bootstrap phase of a greenfield repository, there are no pre-existing runtime code files in the codebase. All files to be created are listed below with references to the tracked specifications from which the planner will derive implementation details:

| File | Role | Data Flow | Reason & Authoritative Reference |
|------|------|-----------|----------------------------------|
| `tests/fixtures/normalization_golden.json` | test / fixture | file-I/O | Greenfield test fixture; defined in `01-RESEARCH.md` lines 518–560 |
| `src/asl/features/normalization.py` | utility / service | transform | Greenfield Python module; defined in `01-RESEARCH.md` lines 451–510 |
| `tests/test_normalization_parity.py` | test | batch | Greenfield Pytest test; defined in `01-RESEARCH.md` lines 233–242, 668–675 |
| `frontend/src/features/normalization.ts` | utility / service | transform | Greenfield TypeScript module; defined in `01-RESEARCH.md` lines 379–450 |
| `frontend/src/features/__tests__/normalization.test.ts` | test | batch | Greenfield Vitest test; defined in `01-RESEARCH.md` lines 234–242, 673 |
| `frontend/src/types/landmarks.ts` | model / types | transform | Greenfield type schemas; defined in `01-RESEARCH.md` lines 381–397 |
| `frontend/src/hooks/useWebcam.ts` | hook | streaming | Greenfield camera hook; defined in `01-RESEARCH.md` lines 47–49, 610–614 |
| `frontend/src/hooks/useHandLandmarker.ts` | hook | streaming | Greenfield perception hook; defined in `01-RESEARCH.md` lines 307–370 |
| `frontend/src/components/CameraFeed.tsx` | component | streaming | Greenfield video preview; defined in `01-RESEARCH.md` lines 183–186, 589–594 |
| `frontend/src/components/DeviceSelector.tsx` | component | event-driven | Greenfield camera dropdown; defined in `01-RESEARCH.md` lines 48, 190–192 |
| `frontend/src/components/SkeletonOverlay.tsx` | component | streaming | Greenfield canvas overlay; defined in `01-RESEARCH.md` lines 51, 578–580 |
| `frontend/src/components/StatusAlerts.tsx` | component | event-driven | Greenfield status badges; defined in `01-RESEARCH.md` lines 49, 76–77 |
| `frontend/src/App.tsx` | component | event-driven | Greenfield main inspection layout; defined in `01-RESEARCH.md` lines 287–289 |

---

## Metadata

**Analog search scope:** Project repository root (`/home/rouqh/asl3`), tracked files via `git ls-files`, `.planning/research/ARCHITECTURE.md`, `.planning/phases/01-camera-ingestion-landmark-perception-normalization-pipeline/01-RESEARCH.md`  
**Files scanned:** 16 tracked repository files  
**Pattern extraction date:** 2026-11-24  
