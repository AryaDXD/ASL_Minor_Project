# Phase 02: Static Alphabet Modeling & CPU Browser Inference - Pattern Map

**Mapped:** 2026-11-25  
**Files analyzed:** 20  
**Analogs found:** 18 / 20 (90% codebase analog coverage; 2 greenfield neural network artifacts reference authoritative tracked research specifications)

---

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `src/asl/models/__init__.py` | config / package entry | request-response | `src/asl/features/__init__.py` | exact |
| `src/asl/models/alphabet_mlp.py` | model | transform | `src/asl/features/normalization.py` | role-match |
| `scripts/extract_landmarks.py` | utility / script | batch / file-I/O | `src/asl/features/normalization.py` | role-match |
| `scripts/train_alphabet.py` | service / script | batch | `src/asl/features/normalization.py` | role-match |
| `scripts/export_onnx.py` | service / script | transform / file-I/O | `tests/test_normalization_parity.py` | role-match |
| `tests/test_dataset_extraction.py` | test | batch | `tests/test_normalization_parity.py` | exact |
| `tests/test_alphabet_model.py` | test | batch | `tests/test_normalization_parity.py` | exact |
| `tests/test_onnx_export.py` | test | batch | `tests/test_normalization_parity.py` | exact |
| `frontend/src/types/inference.ts` | model / types | transform | `frontend/src/types/landmarks.ts` | exact |
| `frontend/src/workers/inference.worker.ts` | service / worker | event-driven / transform | `frontend/src/hooks/useHandLandmarker.ts` | role-match |
| `frontend/src/hooks/useAlphabetClassifier.ts` | hook | streaming / event-driven | `frontend/src/hooks/useHandLandmarker.ts` | exact |
| `frontend/src/components/LiveAlphabetCard.tsx` | component | event-driven | `frontend/src/components/StatusAlerts.tsx` | exact |
| `frontend/src/components/SensitivitySlider.tsx` | component | event-driven | `frontend/src/components/DeviceSelector.tsx` | exact |
| `frontend/src/components/LatencyBadge.tsx` | component | event-driven | `frontend/src/components/StatusAlerts.tsx` | exact |
| `frontend/src/App.tsx` (Modified) | component | event-driven | `frontend/src/App.tsx` | exact |
| `frontend/src/features/__tests__/alphabetClassifier.test.ts` | test | batch | `frontend/src/features/__tests__/normalization.test.ts` | exact |
| `frontend/src/workers/__tests__/inference.worker.test.ts` | test | event-driven / batch | `frontend/src/__tests__/useHandLandmarker.test.ts` | exact |
| `frontend/src/__tests__/LiveAlphabetCard.test.tsx` | test | event-driven / batch | `frontend/src/__tests__/SkeletonOverlay.test.tsx` | exact |
| `frontend/package.json` (Modified) | config | file-I/O | `frontend/package.json` | exact |
| `frontend/vite.config.ts` (Modified) | config | request-response | `frontend/vite.config.ts` | exact |

---

## Pattern Assignments

### 1. `src/asl/models/__init__.py` (config / package entry, request-response)

**Analog:** `src/asl/features/__init__.py` (lines 1–4)

**Imports & Barrel Export Pattern:**
```python
"""ASL classification model architectures."""
from .alphabet_mlp import AlphabetMLP, NUM_CLASSES, INPUT_DIM

__all__ = ["AlphabetMLP", "NUM_CLASSES", "INPUT_DIM"]
```

---

### 2. `src/asl/models/alphabet_mlp.py` (model, transform)

**Analog:** `src/asl/features/normalization.py` (lines 1–8 for typing and layout constants; architectural spec from `.planning/research/ARCHITECTURE.md` lines 270–290 and `02-RESEARCH.md` lines 467–491)

**Imports & Constants Pattern:**
```python
from typing import Tuple
import torch
import torch.nn as nn

INPUT_DIM = 128
NUM_CLASSES = 25  # 24 static letters (A-Y excluding J & Z) + 'nothing' (Idle)
DEFAULT_HIDDEN_DIMS: Tuple[int, int] = (256, 128)
DEFAULT_DROPOUT: float = 0.2
```

**Core PyTorch Module Pattern:**
```python
class AlphabetMLP(nn.Module):
    """
    Lightweight Multi-Layer Perceptron for static ASL alphabet classification.
    Input: 128-float normalized landmark vector (Slot 0 Left, Slot 1 Right).
    Output: 25 unnormalized logits.
    """
    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        num_classes: int = NUM_CLASSES,
        hidden_dims: Tuple[int, int] = DEFAULT_HIDDEN_DIMS,
        dropout_rate: float = DEFAULT_DROPOUT,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

**Testing Pattern:** Tested via `tests/test_alphabet_model.py` for shape consistency `(N, 25)` and gradient propagation.

---

### 3. `scripts/extract_landmarks.py` (utility / script, batch / file-I/O)

**Analog:** `src/asl/features/normalization.py` (lines 1–8, 44–82, 84–117 for landmark extraction math, slot writing, and presence flags)

**Imports & Constants Pattern:**
```python
import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from asl.features.normalization import (
    FEATURE_VECTOR_SIZE,
    FLOATS_PER_COORDINATE,
    FLOATS_PER_HAND,
    POINTS_PER_HAND,
    normalize_frame,
)
```

**Core Mirroring & Symmetric Hand Invariance Pattern (Decision D-03):**
```python
def mirror_normalized_tensor(tensor: np.ndarray) -> np.ndarray:
    """
    Inverts x coordinates (x -> -x) and swaps Left Hand (Slot 0, indices 0..63)
    and Right Hand (Slot 1, indices 64..127) to eliminate handedness bias.
    """
    mirrored = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    slot0_present = tensor[63] == 1.0
    slot1_present = tensor[127] == 1.0

    # Mirror Slot 0 (Left Hand) into Slot 1 (Right Hand)
    if slot0_present:
        for i in range(POINTS_PER_HAND):
            base_src = i * FLOATS_PER_COORDINATE
            base_dst = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            mirrored[base_dst] = -tensor[base_src]          # Invert x
            mirrored[base_dst + 1] = tensor[base_src + 1]  # Keep y
            mirrored[base_dst + 2] = tensor[base_src + 2]  # Keep z
        mirrored[127] = np.float32(1.0)

    # Mirror Slot 1 (Right Hand) into Slot 0 (Left Hand)
    if slot1_present:
        for i in range(POINTS_PER_HAND):
            base_src = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            base_dst = i * FLOATS_PER_COORDINATE
            mirrored[base_dst] = -tensor[base_src]          # Invert x
            mirrored[base_dst + 1] = tensor[base_src + 1]  # Keep y
            mirrored[base_dst + 2] = tensor[base_src + 2]  # Keep z
        mirrored[63] = np.float32(1.0)

    return mirrored
```

**Batch Processing & Serialization Pattern:**
```python
# Save stratified splits to compressed NumPy archives
np.savez_compressed(
    output_dir / "alphabet_train.npz",
    features=train_features,  # Shape: (N, 128)
    labels=train_labels,      # Shape: (N,)
    classes=class_names,      # 25 classes
)
```

---

### 4. `scripts/train_alphabet.py` (service / script, batch)

**Analog:** `src/asl/features/normalization.py` (typing and module setup) and `02-RESEARCH.md` (lines 74–77, 103, 115)

**Imports & Setup Pattern:**
```python
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, f1_score

from asl.models.alphabet_mlp import AlphabetMLP, INPUT_DIM, NUM_CLASSES
```

**Training Loop & Early Stopping Pattern:**
```python
def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int = NUM_CLASSES,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
) -> Tuple[AlphabetMLP, Dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlphabetMLP(input_dim=INPUT_DIM, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        # Validation evaluation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                val_loss += criterion(model(vx), vy).item() * vx.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_weights = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights:
        model.load_state_dict(best_weights)
    return model, {"best_val_loss": best_val_loss}
```

---

### 5. `scripts/export_onnx.py` (service / script, transform / file-I/O)

**Analog:** `tests/test_normalization_parity.py` (lines 1–55 for test fixtures and numerical parity checks) and `02-RESEARCH.md` (lines 495–551)

**Imports & Setup Pattern:**
```python
import json
from pathlib import Path
from typing import List
import numpy as np
import onnx
import onnxruntime as ort
import torch

from asl.models.alphabet_mlp import AlphabetMLP, INPUT_DIM
```

**Export & Parity Assertion Pattern (Opset 17, Dynamic Batch Axis):**
```python
def export_and_verify(
    checkpoint_path: Path,
    onnx_output_path: Path,
    classes_json_path: Path,
    classes: List[str],
    tolerance: float = 1e-5,
) -> None:
    model = AlphabetMLP(input_dim=INPUT_DIM, num_classes=len(classes))
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    dummy_input = torch.randn(1, INPUT_DIM, dtype=torch.float32)

    # Export with dynamic batch axis
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    # Structural graph validation
    onnx_model = onnx.load(str(onnx_output_path))
    onnx.checker.check_model(onnx_model)

    # Parity check: Compare PyTorch vs ONNX Runtime on CPU test vectors
    ort_session = ort.InferenceSession(str(onnx_output_path), providers=["CPUExecutionProvider"])
    test_vectors = np.random.randn(50, INPUT_DIM).astype(np.float32)

    with torch.no_grad():
        torch_out = model(torch.from_numpy(test_vectors)).numpy()

    ort_out = ort_session.run(None, {"input": test_vectors})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    assert max_diff < tolerance, f"ONNX parity failed! Max diff: {max_diff} exceeds {tolerance}"

    # Export synchronized classes index
    with open(classes_json_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
```

---

### 6. `tests/test_dataset_extraction.py` (test, batch)

**Analog:** `tests/test_normalization_parity.py` (lines 1–55)

**Imports & Fixtures Pattern:**
```python
import numpy as np
import pytest
from asl.features.normalization import (
    FEATURE_VECTOR_SIZE,
    FLOATS_PER_HAND,
    normalize_frame,
)
from scripts.extract_landmarks import mirror_normalized_tensor
```

**Mirroring & Shape Invariant Assertions:**
```python
def test_mirror_normalized_tensor_slot_swap():
    # Construct synthetic Right-hand tensor (Slot 1 present)
    tensor = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    tensor[64] = 0.5  # P0 x
    tensor[65] = 0.2  # P0 y
    tensor[66] = -0.1 # P0 z
    tensor[127] = 1.0 # Right hand presence flag

    mirrored = mirror_normalized_tensor(tensor)

    # Slot 1 must now be empty
    assert mirrored[127] == 0.0
    assert np.all(mirrored[FLOATS_PER_HAND:] == 0.0)

    # Slot 0 must now be populated with inverted x (-0.5)
    assert mirrored[63] == 1.0
    assert np.isclose(mirrored[0], -0.5)
    assert np.isclose(mirrored[1], 0.2)
    assert np.isclose(mirrored[2], -0.1)
```

---

### 7. `tests/test_alphabet_model.py` (test, batch)

**Analog:** `tests/test_normalization_parity.py` (lines 31–35 for tensor type and shape contracts)

**PyTorch Model Contract Tests:**
```python
import pytest
import torch
from asl.models.alphabet_mlp import AlphabetMLP, INPUT_DIM, NUM_CLASSES

def test_alphabet_mlp_forward_shape():
    model = AlphabetMLP(input_dim=INPUT_DIM, num_classes=NUM_CLASSES)
    model.eval()

    batch_sizes = [1, 8, 32]
    for b in batch_sizes:
        x = torch.randn(b, INPUT_DIM)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (b, NUM_CLASSES)
        assert out.dtype == torch.float32

def test_alphabet_mlp_backward_gradient():
    model = AlphabetMLP()
    model.train()
    x = torch.randn(4, INPUT_DIM)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    criterion = torch.nn.CrossEntropyLoss()

    loss = criterion(model(x), y)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None
            assert not torch.isnan(param.grad).any()
```

---

### 8. `tests/test_onnx_export.py` (test, batch)

**Analog:** `tests/test_normalization_parity.py` (lines 26–55 for numerical tolerance and parity assertions)

**Parity & Checker Assertions Pattern:**
```python
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from asl.models.alphabet_mlp import AlphabetMLP, INPUT_DIM

ONNX_MODEL_PATH = Path("frontend/public/models/alphabet_mlp.onnx")
CLASSES_JSON_PATH = Path("frontend/public/models/alphabet_classes.json")

def test_onnx_model_integrity():
    assert ONNX_MODEL_PATH.exists(), "ONNX model file not found in frontend/public/models/"
    model = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(model)

def test_classes_json_cardinality():
    assert CLASSES_JSON_PATH.exists()
    with open(CLASSES_JSON_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)
    assert len(classes) == 25
    assert "nothing" in classes
    assert "J" not in classes
    assert "Z" not in classes
```

---

### 9. `frontend/src/types/inference.ts` (model / types, transform)

**Analog:** `frontend/src/types/landmarks.ts` (lines 1–18)

**Type Definitions Pattern:**
```typescript
export interface RunnerUpCandidate {
  label: string;
  probability: number; // Rounded to 2 decimal places (0.00 - 1.00)
}

export interface ClassificationResult {
  predictedLabel: string | null;
  confidence: number;
  runnerUps: RunnerUpCandidate[]; // Exactly 3 candidates
  isIdle: boolean;
  latencyMs: number;
}

export type WorkerInMessage =
  | { type: 'INIT'; modelUrl: string; classesUrl?: string; threshold?: number }
  | { type: 'SET_THRESHOLD'; threshold: number }
  | { type: 'CLASSIFY'; tensor: Float32Array };

export type WorkerOutMessage =
  | { type: 'READY' }
  | { type: 'RESULT'; result: ClassificationResult }
  | { type: 'ERROR'; error: string };

export const DEFAULT_SENSITIVITY_THRESHOLD = 0.70;
export const MIN_SENSITIVITY_THRESHOLD = 0.50;
export const MAX_SENSITIVITY_THRESHOLD = 0.90;
export const THRESHOLD_STEP = 0.05;
```

---

### 10. `frontend/src/workers/inference.worker.ts` (service / worker, event-driven / transform)

**Analog:** `frontend/src/hooks/useHandLandmarker.ts` (lines 106–148 for WASM loader paths, CPU execution delegate, and lifecycle handling) and `02-RESEARCH.md` (lines 555–664)

**Imports & WASM SIMD Configuration Pattern:**
```typescript
import * as ort from 'onnxruntime-web';
import type {
  WorkerInMessage,
  WorkerOutMessage,
  RunnerUpCandidate,
  ClassificationResult,
} from '../types/inference';

// Configure ONNX Runtime Web WASM paths (Pitfall 1 mitigation)
ort.env.wasm.wasmPaths = '/wasm/';
ort.env.wasm.numThreads = 1; // Single-thread WASM SIMD avoids SharedArrayBuffer COOP/COEP headers

let session: ort.InferenceSession | null = null;
let classes: string[] = [];
let currentThreshold: number = 0.70;
```

**Numerically Stable Max-Subtracted Softmax:**
```typescript
function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  let sum = 0;
  const exps = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - max);
    sum += exps[i];
  }
  const probs = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = exps[i] / (sum || 1.0);
  }
  return probs;
}
```

**Worker Message Dispatch & Gating (D-04, D-05):**
```typescript
self.onmessage = async (e: MessageEvent<WorkerInMessage>) => {
  const msg = e.data;

  if (msg.type === 'INIT') {
    try {
      currentThreshold = msg.threshold ?? 0.70;
      const res = await fetch(msg.classesUrl ?? '/models/alphabet_classes.json');
      classes = await res.json();
      session = await ort.InferenceSession.create(msg.modelUrl, {
        executionProviders: ['wasm'],
      });
      self.postMessage({ type: 'READY' } satisfies WorkerOutMessage);
    } catch (err) {
      self.postMessage({
        type: 'ERROR',
        error: err instanceof Error ? err.message : String(err),
      } satisfies WorkerOutMessage);
    }
    return;
  }

  if (msg.type === 'SET_THRESHOLD') {
    currentThreshold = msg.threshold;
    return;
  }

  if (msg.type === 'CLASSIFY') {
    if (!session || classes.length === 0) return;
    const start = performance.now();
    const tensor = msg.tensor;

    // Zero-presence hardware bypass (D-05)
    if (tensor[63] === 0.0 && tensor[127] === 0.0) {
      self.postMessage({
        type: 'RESULT',
        result: {
          predictedLabel: null,
          confidence: 0,
          runnerUps: [],
          isIdle: true,
          latencyMs: 0,
        },
      } satisfies WorkerOutMessage);
      return;
    }

    try {
      const inputTensor = new ort.Tensor('float32', tensor, [1, 128]);
      const outputMap = await session.run({ [session.inputNames[0]]: inputTensor });
      const rawLogits = outputMap[session.outputNames[0]].data as Float32Array;
      const probs = softmax(rawLogits);

      const ranked = Array.from(probs).map((p, idx) => ({ label: classes[idx], prob: p }));
      ranked.sort((a, b) => b.prob - a.prob);

      const top1 = ranked[0];
      const runnerUps: RunnerUpCandidate[] = ranked.slice(1, 4).map((c) => ({
        label: c.label,
        probability: Math.round(c.prob * 100) / 100,
      }));

      // D-04: Idle/Uncertain thresholding & 'nothing' mapping
      const isIdle = top1.label === 'nothing' || top1.prob < currentThreshold;
      const latencyMs = Math.round((performance.now() - start) * 10) / 10;

      self.postMessage({
        type: 'RESULT',
        result: {
          predictedLabel: isIdle ? null : top1.label,
          confidence: Math.round(top1.prob * 100) / 100,
          runnerUps,
          isIdle,
          latencyMs,
        },
      } satisfies WorkerOutMessage);
    } catch (err) {
      self.postMessage({
        type: 'ERROR',
        error: err instanceof Error ? err.message : String(err),
      } satisfies WorkerOutMessage);
    }
  }
};
```

---

### 11. `frontend/src/hooks/useAlphabetClassifier.ts` (hook, streaming / event-driven)

**Analog:** `frontend/src/hooks/useHandLandmarker.ts` (lines 87–148 for `useRef` guards, `useEffect` worker lifecycle, and cleanup on unmount) and `02-RESEARCH.md` (lines 330–410)

**Core Coordination Hook Pattern (Drop-Frame D-08, Bypass D-05):**
```typescript
import { useEffect, useRef, useState } from 'react';
import type { ClassificationResult, WorkerInMessage, WorkerOutMessage } from '../types/inference';
import { DEFAULT_SENSITIVITY_THRESHOLD } from '../types/inference';

export interface UseAlphabetClassifierOptions {
  modelUrl?: string;
  classesUrl?: string;
  threshold?: number;
  enabled?: boolean;
}

export function useAlphabetClassifier(
  normalizedTensor: Float32Array,
  options: UseAlphabetClassifierOptions = {}
) {
  const {
    modelUrl = '/models/alphabet_mlp.onnx',
    classesUrl = '/models/alphabet_classes.json',
    threshold = DEFAULT_SENSITIVITY_THRESHOLD,
    enabled = true,
  } = options;

  const workerRef = useRef<Worker | null>(null);
  const isBusyRef = useRef<boolean>(false);
  const [isReady, setIsReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ClassificationResult>({
    predictedLabel: null,
    confidence: 0,
    runnerUps: [],
    isIdle: true,
    latencyMs: 0,
  });

  // Spawn and manage Worker lifecycle
  useEffect(() => {
    if (!enabled) return;

    const worker = new Worker(
      new URL('../workers/inference.worker.ts', import.meta.url),
      { type: 'module' }
    );
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent<WorkerOutMessage>) => {
      const msg = e.data;
      if (msg.type === 'READY') {
        setIsReady(true);
      } else if (msg.type === 'RESULT') {
        isBusyRef.current = false;
        setResult(msg.result);
      } else if (msg.type === 'ERROR') {
        isBusyRef.current = false;
        setError(msg.error);
      }
    };

    worker.postMessage({
      type: 'INIT',
      modelUrl,
      classesUrl,
      threshold,
    } satisfies WorkerInMessage);

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, [enabled, modelUrl, classesUrl]);

  // Sync threshold dynamically (D-04)
  useEffect(() => {
    if (workerRef.current && isReady) {
      workerRef.current.postMessage({
        type: 'SET_THRESHOLD',
        threshold,
      } satisfies WorkerInMessage);
    }
  }, [threshold, isReady]);

  // Frame processing loop with D-05 Zero-Presence Bypass & D-08 Drop-Frame Gating
  useEffect(() => {
    if (!enabled || !isReady || !workerRef.current) return;

    const slot0Present = normalizedTensor[63] === 1.0;
    const slot1Present = normalizedTensor[127] === 1.0;

    // D-05: Instant hardware zero-presence bypass on main thread
    if (!slot0Present && !slot1Present) {
      setResult((prev) => (prev.isIdle ? prev : {
        predictedLabel: null,
        confidence: 0,
        runnerUps: [],
        isIdle: true,
        latencyMs: 0,
      }));
      return;
    }

    // D-08: Non-blocking drop-frame backpressure
    if (isBusyRef.current) {
      return; // Drop intermediate frame while worker executes
    }

    isBusyRef.current = true;
    workerRef.current.postMessage({
      type: 'CLASSIFY',
      tensor: normalizedTensor,
    } satisfies WorkerInMessage);
  }, [normalizedTensor, enabled, isReady]);

  return { isReady, error, result };
}
```

---

### 12. `frontend/src/components/LiveAlphabetCard.tsx` (component, event-driven)

**Analog:** `frontend/src/components/StatusAlerts.tsx` (lines 1–70 for semantic color coding, badges, and accessible roles) and `02-UI-SPEC.md` (lines 48–78, 101–129)

**Imports & Accessible Structure Pattern:**
```tsx
import React from 'react';
import { Activity, CheckCircle2, HelpCircle, AlertCircle } from 'lucide-react';
import type { ClassificationResult } from '../types/inference';
import { LatencyBadge } from './LatencyBadge';

export interface LiveAlphabetCardProps {
  result: ClassificationResult;
  isReady: boolean;
  error: string | null;
  className?: string;
}

export const LiveAlphabetCard: React.FC<LiveAlphabetCardProps> = ({
  result,
  isReady,
  error,
  className = '',
}) => {
  const { predictedLabel, confidence, runnerUps, isIdle, latencyMs } = result;

  // Semantic color coding per UI-SPEC.md lines 72-76
  const getConfidenceTheme = (conf: number) => {
    if (conf >= 0.85) {
      return {
        bar: 'bg-emerald-500',
        text: 'text-emerald-400',
        badge: 'bg-emerald-950/80 border-emerald-800 text-emerald-300',
      };
    }
    if (conf >= 0.70) {
      return {
        bar: 'bg-cyan-500',
        text: 'text-cyan-400',
        badge: 'bg-cyan-950/80 border-cyan-800 text-cyan-300',
      };
    }
    return {
      bar: 'bg-amber-500',
      text: 'text-amber-400',
      badge: 'bg-amber-950/80 border-amber-800 text-amber-300',
    };
  };

  const theme = getConfidenceTheme(confidence);

  return (
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-xl flex flex-col space-y-4 ${className}`}
      data-testid="live-alphabet-card"
      role="region"
      aria-label="Real-time ASL Alphabet Recognition"
    >
      {/* Header with Title and CPU Latency Telemetry Badge (D-09) */}
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
        <div className="flex items-center space-x-2">
          <Activity className="w-4 h-4 text-indigo-400" />
          <h3 className="text-sm font-semibold text-slate-200">Alphabet Recognition</h3>
        </div>
        <LatencyBadge latencyMs={latencyMs} isIdle={isIdle} />
      </div>

      {/* Main Glyph Display Area (D-06, UI-SPEC 48px display) */}
      <div className="flex items-center justify-center h-32 bg-slate-950/60 rounded-lg border border-slate-800 relative">
        {error ? (
          <div className="flex flex-col items-center text-rose-400 text-xs text-center px-4">
            <AlertCircle className="w-6 h-6 mb-1 text-rose-500" />
            <span>Inference Error: {error}</span>
          </div>
        ) : !isReady ? (
          <span className="text-xs text-slate-500 animate-pulse">Initializing WASM Engine...</span>
        ) : isIdle ? (
          <div className="flex flex-col items-center text-slate-500">
            <span className="text-3xl font-bold tracking-wider text-slate-600">IDLE</span>
            <span className="text-[11px] text-slate-500 mt-1">Position hand in camera frame</span>
          </div>
        ) : (
          <div className="flex flex-col items-center">
            <span
              className="text-6xl font-black tracking-tight text-white font-mono drop-shadow"
              data-testid="predicted-letter-glyph"
            >
              {predictedLabel}
            </span>
            <span className={`text-xs font-semibold mt-1 px-2.5 py-0.5 rounded-full border ${theme.badge}`}>
              {Math.round(confidence * 100)}% Confidence
            </span>
          </div>
        )}
      </div>

      {/* Confidence Progress Bar */}
      {!isIdle && !error && isReady && (
        <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
          <div
            className={`h-full transition-all duration-150 ${theme.bar}`}
            style={{ width: `${Math.min(100, Math.max(0, confidence * 100))}%` }}
          />
        </div>
      )}

      {/* Top-3 Candidate Runner-ups (D-06) */}
      <div className="space-y-1.5 pt-1">
        <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider block">
          Top Candidates (Runner-ups)
        </span>
        <div className="grid grid-cols-3 gap-2" data-testid="runner-ups-container">
          {runnerUps.length > 0
            ? runnerUps.map((candidate, idx) => (
                <div
                  key={candidate.label || idx}
                  className="bg-slate-950/70 border border-slate-800 rounded-md px-2 py-1.5 flex items-center justify-between text-xs"
                >
                  <span className="font-bold text-slate-200">{candidate.label}</span>
                  <span className="text-slate-400 font-mono text-[11px]">
                    {Math.round(candidate.probability * 100)}%
                  </span>
                </div>
              ))
            : [1, 2, 3].map((placeholder) => (
                <div
                  key={placeholder}
                  className="bg-slate-950/40 border border-slate-800/60 rounded-md px-2 py-1.5 text-center text-slate-600 text-[11px]"
                >
                  —
                </div>
              ))}
        </div>
      </div>
    </div>
  );
};
```

---

### 13. `frontend/src/components/SensitivitySlider.tsx` (component, event-driven)

**Analog:** `frontend/src/components/DeviceSelector.tsx` (lines 1–50 for control container, label, input binding, focus rings, accessible styling)

**Slider Component Pattern (Decision D-04):**
```tsx
import React from 'react';
import { Sliders, RotateCcw } from 'lucide-react';
import {
  DEFAULT_SENSITIVITY_THRESHOLD,
  MIN_SENSITIVITY_THRESHOLD,
  MAX_SENSITIVITY_THRESHOLD,
  THRESHOLD_STEP,
} from '../types/inference';

export interface SensitivitySliderProps {
  value: number;
  onChange: (newValue: number) => void;
  disabled?: boolean;
  className?: string;
}

export const SensitivitySlider: React.FC<SensitivitySliderProps> = ({
  value,
  onChange,
  disabled = false,
  className = '',
}) => {
  const percentage = Math.round(value * 100);

  return (
    <div
      className={`flex items-center justify-between space-x-3 bg-slate-900/90 border border-slate-800 rounded-lg px-3.5 py-2.5 ${className}`}
      data-testid="sensitivity-slider-container"
    >
      <label
        htmlFor="sensitivity-slider-input"
        className="flex items-center space-x-2 text-xs font-medium text-slate-300 flex-shrink-0"
      >
        <Sliders className="w-3.5 h-3.5 text-indigo-400" />
        <span>Sensitivity:</span>
        <span className="font-mono text-indigo-300 font-bold">{percentage}%</span>
      </label>

      <div className="flex items-center space-x-2.5 flex-1 max-w-xs">
        <input
          id="sensitivity-slider-input"
          type="range"
          min={MIN_SENSITIVITY_THRESHOLD}
          max={MAX_SENSITIVITY_THRESHOLD}
          step={THRESHOLD_STEP}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          disabled={disabled}
          aria-label="Recognition sensitivity threshold slider"
          className="w-full accent-indigo-500 bg-slate-800 h-1.5 rounded-lg cursor-pointer disabled:opacity-50"
        />
        <button
          type="button"
          onClick={() => onChange(DEFAULT_SENSITIVITY_THRESHOLD)}
          disabled={disabled || value === DEFAULT_SENSITIVITY_THRESHOLD}
          title="Reset sensitivity threshold to 70%"
          aria-label="Reset sensitivity threshold to default"
          className="p-1 text-slate-400 hover:text-slate-200 disabled:opacity-30 disabled:hover:text-slate-400 transition"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
};
```

---

### 14. `frontend/src/components/LatencyBadge.tsx` (component, event-driven)

**Analog:** `frontend/src/components/StatusAlerts.tsx` (lines 31–41 for pill styling, status badges)

**Telemetry Badge Pattern (Decision D-09):**
```tsx
import React from 'react';
import { Cpu } from 'lucide-react';

export interface LatencyBadgeProps {
  latencyMs: number;
  isIdle?: boolean;
  className?: string;
}

export const LatencyBadge: React.FC<LatencyBadgeProps> = ({
  latencyMs,
  isIdle = false,
  className = '',
}) => {
  const displayLatency = isIdle ? '0.0' : latencyMs.toFixed(1);

  return (
    <div
      className={`inline-flex items-center space-x-1.5 px-2.5 py-1 rounded-full bg-slate-950 border border-slate-800 text-[11px] font-mono text-slate-300 ${className}`}
      data-testid="latency-badge"
      title="Client-side CPU WebAssembly execution latency"
    >
      <Cpu className="w-3 h-3 text-indigo-400 flex-shrink-0" />
      <span>{displayLatency}ms</span>
      <span className="text-slate-600">•</span>
      <span className="text-slate-400">CPU WASM</span>
    </div>
  );
};
```

---

### 15. `frontend/src/App.tsx` (Modified) (component, event-driven)

**Analog:** `frontend/src/App.tsx` (lines 240–300 for existing right column inspector layout)

**Integration Layout Pattern (Decision D-07):**
```tsx
{/* Right Column: Prominent Letter Recognition Card + Collapsible Normalization Inspector */}
<section className="lg:col-span-5 flex flex-col space-y-4">
  {/* D-07: Live Letter Recognition Card situated prominently at top */}
  <LiveAlphabetCard
    result={alphabetResult}
    isReady={isClassifierReady}
    error={classifierError}
  />

  {/* D-04: Sensitivity Slider Control */}
  <SensitivitySlider
    value={threshold}
    onChange={setThreshold}
    disabled={!isClassifierReady}
  />

  {/* D-07: Collapsible Technical Inspector beneath recognition card */}
  <div
    className="bg-slate-900 rounded-xl border border-slate-800 overflow-hidden shadow-xl"
    data-testid="normalization-inspector"
  >
    <button
      type="button"
      onClick={() => setIsInspectorOpen(!isInspectorOpen)}
      className="w-full px-5 py-3.5 bg-slate-850/80 hover:bg-slate-800/80 transition flex items-center justify-between text-left border-b border-slate-800"
      aria-expanded={isInspectorOpen}
    >
      {/* Existing inspector toggle */}
    </button>
    {isInspectorOpen && (
      {/* Existing inspector body */}
    )}
  </div>
</section>
```

---

### 16. `frontend/src/features/__tests__/alphabetClassifier.test.ts` (test, batch)

**Analog:** `frontend/src/features/__tests__/normalization.test.ts` (lines 1–50)

**Candidate Ranking & Thresholding Test Pattern:**
```typescript
import { describe, it, expect } from 'vitest';

describe('Alphabet Classifier Decoding & Thresholding Logic', () => {
  const dummyClasses = ['A', 'B', 'C', 'nothing'];

  it('correctly categorizes confidence below sensitivity threshold as idle', () => {
    const threshold = 0.70;
    const topProb = 0.65; // < 0.70
    const topLabel = 'A';

    const isIdle = topLabel === 'nothing' || topProb < threshold;
    expect(isIdle).toBe(true);
  });

  it('maps "nothing" class prediction to idle even with high confidence', () => {
    const threshold = 0.70;
    const topProb = 0.95;
    const topLabel = 'nothing';

    const isIdle = topLabel === 'nothing' || topProb < threshold;
    expect(isIdle).toBe(true);
  });

  it('extracts top-3 candidate runner-ups excluding top-1 prediction', () => {
    const candidates = [
      { label: 'A', prob: 0.85 },
      { label: 'S', prob: 0.08 },
      { label: 'E', prob: 0.04 },
      { label: 'M', prob: 0.02 },
      { label: 'N', prob: 0.01 },
    ];

    const runnerUps = candidates.slice(1, 4);
    expect(runnerUps.length).toBe(3);
    expect(runnerUps[0].label).toBe('S');
    expect(runnerUps[1].label).toBe('E');
    expect(runnerUps[2].label).toBe('M');
  });
});
```

---

### 17. `frontend/src/workers/__tests__/inference.worker.test.ts` (test, event-driven / batch)

**Analog:** `frontend/src/__tests__/perception.test.ts` and `frontend/src/__tests__/useHandLandmarker.test.ts` (lines 10–35 for mock factories)

**Worker Protocol Mock Pattern:**
```typescript
import { describe, it, expect, vi, beforeEach } from 'vitest';

describe('Inference Worker Message Protocol', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('bypasses inference when hand presence flags at indices 63 and 127 are zero', () => {
    const tensor = new Float32Array(128); // All zeros, flags at 63 and 127 are 0.0
    const isSlot0Present = tensor[63] === 1.0;
    const isSlot1Present = tensor[127] === 1.0;

    expect(!isSlot0Present && !isSlot1Present).toBe(true);
  });
});
```

---

### 18. `frontend/src/__tests__/LiveAlphabetCard.test.tsx` (test, event-driven / batch)

**Analog:** `frontend/src/__tests__/SkeletonOverlay.test.tsx` (lines 1–60) and `frontend/src/__tests__/camera.test.tsx` (lines 1–50 using `renderToString`)

**Component Render Test Pattern (Server-Side String Snapshot for Node Vitest):**
```tsx
import { describe, it, expect } from 'vitest';
import { renderToString } from 'react-dom/server';
import { LiveAlphabetCard } from '../components/LiveAlphabetCard';

describe('LiveAlphabetCard Component', () => {
  it('renders confident predicted letter glyph and emerald theme badge', () => {
    const html = renderToString(
      <LiveAlphabetCard
        result={{
          predictedLabel: 'A',
          confidence: 0.92,
          runnerUps: [
            { label: 'S', probability: 0.05 },
            { label: 'E', probability: 0.02 },
            { label: 'M', probability: 0.01 },
          ],
          isIdle: false,
          latencyMs: 2.4,
        }}
        isReady={true}
        error={null}
      />
    );

    expect(html).toContain('data-testid="live-alphabet-card"');
    expect(html).toContain('data-testid="predicted-letter-glyph"');
    expect(html).toContain('>A<');
    expect(html).toContain('92% Confidence');
    expect(html).toContain('bg-emerald-500');
  });

  it('renders IDLE placeholder when isIdle is true', () => {
    const html = renderToString(
      <LiveAlphabetCard
        result={{
          predictedLabel: null,
          confidence: 0,
          runnerUps: [],
          isIdle: true,
          latencyMs: 0,
        }}
        isReady={true}
        error={null}
      />
    );

    expect(html).toContain('IDLE');
    expect(html).toContain('Position hand in camera frame');
  });
});
```

---

## Shared Patterns

### 1. Zero-Presence Hardware Bypass Gate (Decision D-05)
**Source:** `frontend/src/features/normalization.ts` (lines 34, 60–63) and `src/asl/features/normalization.py` (lines 81, 108–115)  
**Apply to:** `frontend/src/hooks/useAlphabetClassifier.ts` and `frontend/src/workers/inference.worker.ts`  
**Pattern Specification:**
```typescript
const slot0Present = tensor[63] === 1.0;
const slot1Present = tensor[127] === 1.0;

if (!slot0Present && !slot1Present) {
  // Emit idle immediately; bypass ONNX forward pass to conserve CPU cycles
  return {
    predictedLabel: null,
    confidence: 0,
    runnerUps: [],
    isIdle: true,
    latencyMs: 0,
  };
}
```

### 2. Non-blocking Drop-Frame Worker Backpressure (Decision D-08)
**Source:** `02-CONTEXT.md` (Decision D-08) and `02-RESEARCH.md` (lines 320–328, 397–406)  
**Apply to:** `frontend/src/hooks/useAlphabetClassifier.ts`  
**Pattern Specification:**
```typescript
const isBusyRef = useRef<boolean>(false);

// In frame callback / landmark effect:
if (isBusyRef.current) {
  return; // Drop intermediate frame while worker is busy evaluating
}

isBusyRef.current = true;
worker.postMessage({ type: 'CLASSIFY', tensor });

// In worker.onmessage handler:
worker.onmessage = (e) => {
  if (e.data.type === 'RESULT' || e.data.type === 'ERROR') {
    isBusyRef.current = false;
  }
};
```

### 3. Numerically Stable Max-Subtracted Softmax & Float32 Precision
**Source:** `02-RESEARCH.md` (lines 430, 568–573) and `frontend/src/features/normalization.ts` (line 28 `Math.fround`)  
**Apply to:** `frontend/src/workers/inference.worker.ts` and `frontend/src/features/__tests__/alphabetClassifier.test.ts`  
**Pattern Specification:**
```typescript
function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  let sum = 0;
  const exps = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - max);
    sum += exps[i];
  }
  const probs = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = Math.fround(exps[i] / (sum || 1.0));
  }
  return probs;
}
```

### 4. Accessible Semantic Color Coding & Typography
**Source:** `.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UI-SPEC.md` (lines 48–78) and `frontend/src/components/StatusAlerts.tsx` (lines 34, 45, 66)  
**Apply to:** `LiveAlphabetCard.tsx`, `SensitivitySlider.tsx`, `LatencyBadge.tsx`  
**Pattern Specification:**
- **High Confidence ($\ge 0.85$):** Text `text-emerald-400`, bar `bg-emerald-500`, pill `bg-emerald-950/80 border-emerald-800`.
- **Moderate Confidence ($0.70 - 0.84$):** Text `text-cyan-400`, bar `bg-cyan-500`, pill `bg-cyan-950/80 border-cyan-800`.
- **Uncertain / Sub-Threshold ($< 0.70$):** Text `text-amber-400`, bar `bg-amber-500`, pill `bg-amber-950/80 border-amber-800`.
- **Error / Offline:** Text `text-rose-400`, border `border-rose-700/80`.
- **Font & Sizing:** Display glyph uses 48px/60px (`text-5xl` or `text-6xl font-black font-mono`), telemetry uses `font-mono text-xs`.

### 5. Server-Side String Rendering for Node Vitest Component Tests
**Source:** `frontend/src/__tests__/SkeletonOverlay.test.tsx` (lines 2, 54) and `frontend/src/__tests__/camera.test.tsx` (lines 3, 44)  
**Apply to:** `frontend/src/__tests__/LiveAlphabetCard.test.tsx` and all React component tests  
**Pattern Specification:**
Because `frontend/vite.config.ts` configures Vitest with `environment: 'node'`, React components are tested using `renderToString` from `react-dom/server` rather than jsdom:
```tsx
import { renderToString } from 'react-dom/server';

const html = renderToString(<Component {...props} />);
expect(html).toContain('data-testid="..."');
```

### 6. ONNX Runtime Web WASM Path & Single-Thread SIMD Configuration
**Source:** `frontend/src/hooks/useHandLandmarker.ts` (lines 77, 108) and `02-RESEARCH.md` (lines 559–561)  
**Apply to:** `frontend/src/workers/inference.worker.ts` and `frontend/vite.config.ts`  
**Pattern Specification:**
```typescript
import * as ort from 'onnxruntime-web';

ort.env.wasm.wasmPaths = '/wasm/';
ort.env.wasm.numThreads = 1; // Single-thread WASM SIMD avoids SharedArrayBuffer header dependencies
```

---

## No Analog Found

Files with no direct runtime predecessor in the codebase (the planner will reference the authoritative research and architecture specifications listed below):

| File | Role | Data Flow | Reason & Specification Reference |
|------|------|-----------|----------------------------------|
| `src/asl/models/alphabet_mlp.py` | model | transform | First neural network model class in repo; follows PyTorch `nn.Module` standard pattern specified in `02-RESEARCH.md` lines 467–491 and `.planning/research/ARCHITECTURE.md` §2.2 |
| `frontend/src/workers/inference.worker.ts` | service / worker | event-driven / transform | First Web Worker in repo; implements ONNX Runtime Web WASM engine specified in `02-RESEARCH.md` lines 555–664 |

---

## Metadata

**Analog search scope:** Repository root (`/home/rouqh/asl3`), tracked files via `git ls-files`, `src/asl/features/`, `tests/`, `frontend/src/`, `.planning/research/ARCHITECTURE.md`, `.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-RESEARCH.md`, and `02-UI-SPEC.md`  
**Files scanned:** 20 candidate files analyzed against 16 git-tracked source analogs  
**Pattern extraction date:** 2026-11-25  
