# Phase 02: Static Alphabet Modeling & CPU Browser Inference - Research

**Researched:** 2026-11-25  
**Domain:** Deep Learning Classification, PyTorch MLP Modeling, ONNX Export, Browser CPU WASM Inference, Web Workers  
**Confidence:** HIGH  

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

#### Training Data & Dataset Strategy
- **D-01:** Target classes: 24 static letters (A–Y excluding motion letters J & Z) plus the `nothing` class mapped to Idle/Background (25 classes total). Dynamic motion letters J and Z are explicitly deferred to Phase 3 temporal trajectory modeling — **Reversibility:** costly — Defines classification layer output dimension (25 units) across training, ONNX export, and client decoding.
- **D-02:** Landmark Extraction Volume: Agent discretion to optimize sample size during extraction script benchmarking based on class landmark detection rates (targeting ~1,000–3,000 high-confidence samples per class with stratified train/validation/test splits) — **Reversibility:** reversible — Extraction script generates versioned landmark dataset in `data/features/`.
- **D-03:** Symmetric Hand Invariance Augmentation: Automatically mirror normalized landmarks during dataset preparation and training so the model recognizes fingerspelling from either Left hand (Slot 0) or Right hand (Slot 1) without hand preference restriction — **Reversibility:** costly — Prevents handedness bias in model weights.

#### Idle & Ambiguity Handling
- **D-04:** Dynamic Confidence Thresholding: Default threshold of 0.70 with a user-facing sensitivity slider (range 0.50 to 0.90) in the UI. Predictions below the threshold or predicting the `nothing` class are categorized as Idle / Uncertain — **Reversibility:** reversible — Provides flexible adaptation to variable webcam clarity while fulfilling ALP-03.
- **D-05:** Zero-Presence Hardware Bypass: When hand presence flags at indices 63 and 127 are both 0.0 (no hands visible in webcam), skip ONNX inference entirely and emit Idle state immediately — **Reversibility:** reversible — Eliminates unnecessary CPU cycles and power consumption.

#### Prediction UI & Visual Feedback
- **D-06:** Prominent Letter Card + Top-3 Runner-ups: Render a large predicted letter card (font size 4xl/5xl) with a color-coded confidence progress bar (emerald $\ge 0.85$, cyan $0.70-0.84$, amber $< 0.70$) and top-3 candidate runner-up probabilities (e.g. `A: 92%`, `S: 5%`, `E: 2%`) — **Reversibility:** reversible — Offers clear visual feedback for signers adjusting handshape nuances.
- **D-07:** Dashboard Layout Placement: Position the Live Letter Recognition Card prominently at the top of the right column, with the technical Normalization Inspector collapsible underneath it — **Reversibility:** reversible — Keeps primary signing feedback at eye level adjacent to the video feed.

#### Inference Worker & Performance Telemetry
- **D-08:** Non-blocking Drop-frame Strategy: The Web Worker processes the latest available normalized tensor; if the worker is still computing when a new camera frame arrives, intermediate frames are dropped to guarantee zero latency buildup and sub-10ms UI responsiveness — **Reversibility:** reversible.
- **D-09:** Live CPU Telemetry Badge: Render a real-time CPU latency badge (e.g., `Inference: 3.2ms • 30 FPS • CPU WASM`) in the UI header / card to provide empirical proof of academic sub-10ms CPU inference requirements — **Reversibility:** reversible.

### the agent's Discretion
- Exact MLP hidden layer dimensions (e.g., [256, 128] vs [128, 64]) with ReLU/GELU and Dropout (0.2) based on validation accuracy and ONNX WASM execution speed.
- Multiprocessing batch size and worker count in `extract_landmarks.py`.
- Exact UI slider styling and tooltip explanations for sensitivity adjustment.

### Deferred Ideas (OUT OF SCOPE)
- **Dynamic letters J and Z:** Motion stroke trajectory modeling is deferred to Phase 3 (`ALP-02`).
- **Debounced sentence typing / word buffer:** Majority voting text accumulation is deferred to Phase 3 (`BUF-01`, `BUF-02`, `BUF-03`).
- **Whole-word sign recognition:** WLASL100 isolated sign vocabulary is deferred to Phase 4 (`SGN-01`–`SGN-03`).
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| **ALP-01** | System classifies 24 static ASL alphabet letters (A–Z excluding J and Z) from normalized hand landmarks with predicted label and confidence score | PyTorch Multi-Layer Perceptron (MLP) trained on 128-float normalized landmark features for 24 static alphabet classes + `nothing` (25 classes total); exported to ONNX Opset 17 with dynamic batch axis and evaluated in browser via `onnxruntime-web`. |
| **ALP-03** | System detects an idle or uncertain state when confidence falls below threshold (< 0.70) or hands are lowered, preventing spurious letter classifications | Handled by dual-layer rejection: (1) Hardware-level zero-presence bypass in TypeScript/Worker inspecting binary presence flags at index 63 and 127; (2) Softmax thresholding (< 0.70 default, slider adjustable 0.50–0.90) and mapping the `nothing` class to Idle/Uncertain. |
| **DEP-01** | Model inference executes locally in the web browser on consumer CPU hardware using ONNX Runtime Web WASM with SIMD optimization | ONNX model is executed client-side via `onnxruntime-web` compiled to WebAssembly (WASM) with single-thread SIMD execution (`ort.env.wasm.numThreads = 1`), achieving < 2ms latency on 69k-parameter MLP without requiring WebGPU or discrete GPU. |
| **DEP-02** | MediaPipe landmark extraction and ONNX model evaluation run in a dedicated Web Worker to maintain UI fluidity at >= 20-30 FPS without main thread blocking | Model inference is offloaded to `frontend/src/workers/inference.worker.ts` with a non-blocking drop-frame backpressure mechanism (`isBusyRef`), ensuring the React main thread remains unblocked and zero frame latency accumulates. |
</phase_requirements>

## Project Constraints (from GEMINI.md)

- **Platform**: Browser deployment with CPU inference (WASM) — Must run smoothly on standard consumer laptops without dedicated GPUs.
- **Privacy**: Raw webcam frames remain local on-device — Never streamed to backend or third-party LLMs (DEP-03).
- **Linguistic**: Must strictly respect ASL grammar and conventions — Not British/Indian sign language, and distinct from signed English.
- **Reproducibility**: Signer-independent data splits and versioned datasets — Prevent data leakage between train and test sets.
- **Stack Mandates**: Python 3.11/3.12 with PyTorch 2.5+/2.6+, MediaPipe Tasks Vision (`hand_landmarker.task`), ONNX Opset 17, `onnxruntime-web` WASM, React 18.3/19.0 with Vite 6.0 and TypeScript 5.7+.
- **Forbidden Patterns**:
  - No legacy `@mediapipe/hands` or CDN script injections.
  - No raw webcam video streaming to cloud/LLM.
  - No client-side LLM API invocations.
  - No heavy 3D video CNNs (I3D, SlowFast, VideoMAE).
  - No random `train_test_split(shuffle=True)` on video/signer data without signer grouping.
  - No direct frame-level character emission without debouncing/voting (deferred to Phase 3).
  - No unconstrained autoregressive translation prompts.

---

## Summary

Phase 02 connects the client-side landmark perception pipeline created in Phase 01 to a high-speed, local neural network classifier. The objective is real-time, signer-invariant recognition of 24 static American Sign Language alphabet letters (A through Y, explicitly omitting dynamic motion letters J and Z) plus an Idle/Background class (`nothing`), totaling 25 classification classes.

The workflow begins offline in Python: an extraction script (`scripts/extract_landmarks.py`) processes images from `dataset/ASL_Alphabet_Dataset/asl_alphabet_train` using Google AI Edge's `hand_landmarker.task` model bundle. Extracted 21-joint 3D coordinates are deterministically normalized into 128-float tensors using the verified rigid palm algorithm (`src/asl/features/normalization.py`). Crucially, the dataset is expanded via **Symmetric Hand Invariance Augmentation** (Decision D-03): mirroring normalized coordinates ($x \to -x$) and swapping Left Hand (Slot 0) and Right Hand (Slot 1) representations. This guarantees that left-handed signers achieve identical classification accuracy to right-handed signers.

A compact PyTorch Multi-Layer Perceptron (MLP) is trained (`scripts/train_alphabet.py`) on the 128-float tensors and exported to ONNX Opset 17 (`scripts/export_onnx.py`). The exported model (~280 KB) is deployed into `frontend/public/models/alphabet_mlp.onnx` and evaluated in the browser via `onnxruntime-web` (WebAssembly with SIMD) inside a dedicated Web Worker (`frontend/src/workers/inference.worker.ts`). To maintain UI fluidity (DEP-02), a drop-frame backpressure mechanism discards intermediate frames if the worker is busy, while a zero-presence hardware bypass (D-05) skips inference entirely when no hands are in view. The React UI renders a prominent letter card with top-3 runner-ups, an adjustable sensitivity slider, and live CPU latency telemetry (D-06, D-09).

**Primary recommendation:** Use a 3-layer MLP `[128 -> 256 -> 128 -> 25]` with ReLU and Dropout(0.2), export with ONNX Opset 17 and dynamic batch axis, deploy in a dedicated Web Worker with `onnxruntime-web` single-thread WASM SIMD, and implement zero-presence flag gating at tensor indices 63 and 127.

---

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| **Offline Landmark Extraction** | Offline Python (`scripts/extract_landmarks.py`) | — | High-throughput batch processing of static dataset images using MediaPipe Tasks Vision (`hand_landmarker.task`). |
| **Deterministic Normalization** | Shared (`src/asl/features/` & `frontend/src/features/`) | — | Mathematical parity rig guarantees exact 128-float layout match ($< 10^{-5}$ float tolerance) across Python training and browser inference. |
| **Symmetric Hand Invariance** | Offline Feature Generation / Training | — | Inverts $x$-coordinates and swaps Slot 0 (Left) and Slot 1 (Right) so neural network weights have zero handedness bias. |
| **Alphabet Model Training & Parity Export** | Offline Python (`scripts/train_alphabet.py`, `scripts/export_onnx.py`) | — | Trains PyTorch MLP, evaluates macro-metrics, exports to ONNX Opset 17, and verifies numerical parity against PyTorch fixtures. |
| **Model Storage & Asset Delivery** | Static Distribution (`frontend/public/models/`) | — | Serves static `.onnx` model bundle (~280 KB) and `.json` class index alongside existing MediaPipe `.task` files. |
| **Real-time Neural Network Evaluation** | Browser Client (Web Worker WASM) | — | Evaluates ONNX graph on CPU via `onnxruntime-web` WebAssembly SIMD off the main React rendering thread. |
| **Zero-Presence Hardware Bypass** | Browser Client (Web Worker & Hook) | — | Inspects binary presence flags at indices 63 and 127; skips ONNX evaluation immediately when hands are absent. |
| **Confidence Thresholding & Top-3 Candidates** | Browser Client (Inference Worker / Hook) | — | Calculates stable softmax probabilities, extracts top-3 candidate runner-ups, and applies dynamic sensitivity threshold. |
| **Recognition UI & Telemetry** | Browser Client (React UI Component) | — | Renders prominent letter card, confidence color progress bar, runner-ups, sensitivity slider, and live CPU latency badge. |

---

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| **Python** | `3.11.x` / `3.12.x` | Offline feature extraction, training, and export environment | Stable runtime with verified precompiled wheels for PyTorch, MediaPipe, OpenCV, and ONNX. Verified in repo: `.venv/bin/python` is Python 3.12.16. |
| **PyTorch** | `2.5.x` / `2.6.x` | MLP neural network design, training, and ONNX export | Industry standard for deep learning; provides clean `torch.onnx.export` with Opset 17 and dynamic batch axis support. |
| **MediaPipe Tasks Vision (Python)** | `>= 0.10.14` | Offline hand landmark extraction on dataset images | Official Google AI Edge suite; uses identical `hand_landmarker.task` weights as browser client for exact perception parity. |
| **onnx** | `>= 1.17.0` | ONNX model graph checking, metadata injection, and validation | Validates computational graph structure (`onnx.checker.check_model`) before client deployment. |
| **onnxruntime-web** | `^1.20.0` | Client-side CPU neural network inference | WebAssembly engine with SIMD acceleration; executes 128-float MLP forward pass in < 2ms on CPU without requiring WebGPU. |
| **React** | `^18.3.1` | Client UI rendering and reactive state management | Component hierarchy managing video feed, live letter card, sensitivity slider, and latency telemetry. |
| **TypeScript** | `^5.7.2` | Type-safe inference messages and tensor structures | Enforces strict compile-time types for worker messages, probabilities, and 128-float tensor layouts. |
| **Vite** | `^6.0.0` | Frontend bundler and dev server | Modern ES module bundler supporting native Web Workers via `new Worker(new URL(...), { type: 'module' })`. |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| **NumPy** | `^1.26.4` | Coordinate mathematics and feature serialization | Used in `extract_landmarks.py`, `normalization.py`, and dataset `.npz` storage. [VERIFIED: pyproject.toml:9] |
| **scikit-learn** | `^1.5.0` / `^1.6.0` | Evaluation metrics and stratified dataset splits | Computes Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix, and stratified train/val/test partitions. |
| **OpenCV Python** (`opencv-python`) | `^4.10.0` | Image loading and color space conversion | Loads JPEG images from `dataset/ASL_Alphabet_Dataset` into BGR/RGB numpy arrays for MediaPipe. |
| **Lucide React** (`lucide-react`) | `^0.460.0` | Accessible UI icons | Icons for CPU telemetry badge (`Cpu`, `Zap`), sliders (`Sliders`), and letter card status (`CheckCircle2`, `HelpCircle`, `Activity`). |
| **Vitest** | `^2.1.8` | Client unit testing | Automated unit tests for inference worker protocol, thresholding, and top-3 sorting logic. [VERIFIED: frontend/package.json:20] |
| **Pytest** | `^8.3.0` / `9.2.0` | Python test runner | Automated tests for PyTorch MLP training, ONNX export validity, and numerical parity. [VERIFIED: .venv pip list: 9.2.0] |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| **Multi-Layer Perceptron (MLP)** | Convolutional Neural Network (CNN) on raw pixels | CNN requires 50–200x more compute, high memory, and cannot run sub-5ms on WASM CPU. Pre-extracted landmarks + MLP achieves > 95% accuracy with 69k parameters and < 2ms latency. |
| **ONNX Runtime Web (WASM)** | TensorFlow.js (TFJS) | TFJS requires complex two-step conversion (`PyTorch -> ONNX -> TF -> TFJS`) with higher memory overhead and slower WASM SIMD performance on linear layers. |
| **Web Worker Inference** | Main Thread Synchronous Inference | Running inference on main thread causes noticeable dropped camera frames during fast hand movements when inference and rendering compete for CPU cycles. |
| **Symmetric Hand Invariance Augmentation** | Training separate Left-hand and Right-hand models | Doubling models requires dual inference sessions in browser. Mirroring coordinates ($x \to -x$) and swapping slots in training produces a single model that natively recognizes both hands. |

**Installation:**
```bash
# Python training & export dependencies (in .venv)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install mediapipe opencv-python onnx onnxruntime scikit-learn

# Frontend browser inference dependencies (in frontend/)
cd frontend && npm install onnxruntime-web@^1.20.0
```

---

## Package Legitimacy Audit

| Package | Registry | Age | Downloads | Source Repo | Verdict | Disposition |
|---------|----------|-----|-----------|-------------|---------|-------------|
| `onnxruntime-web` | npm | 6 yrs (v1.20 Oct 2026) | 8.07M/wk | github.com/Microsoft/onnxruntime | [OK] | Approved — Official Microsoft ONNX WebAssembly engine |
| `torch` | PyPI | 8 yrs (v2.5 Oct 2026) | 45M/mo | pytorch.org | [OK] | Approved — Official PyTorch machine learning library |
| `mediapipe` | PyPI | 5 yrs (v0.10 Nov 2026) | 12M/mo | github.com/google/mediapipe | [OK] | Approved — Official Google AI Edge perception library |
| `opencv-python` | PyPI | 8 yrs (v4.10 Nov 2026) | 35M/mo | github.com/opencv/opencv-python | [OK] | Approved — Official OpenCV computer vision bindings |
| `onnx` | PyPI | 7 yrs (v1.17 Oct 2026) | 28M/mo | onnx.ai / github.com/onnx/onnx | [OK] | Approved — Official Linux Foundation ONNX serialization library |
| `scikit-learn` | PyPI | 14 yrs (v1.5 Sep 2026) | 50M/mo | github.com/scikit-learn/scikit-learn | [OK] | Approved — Standard academic machine learning evaluation toolkit |

**Packages removed due to [SLOP] verdict:** None  
**Packages flagged as suspicious [SUS]:** None (GSD-tools seam reported "too-new" solely due to recent October/November 2026 maintenance patch releases; all 6 packages are verified top-tier foundation projects).

---

## Architecture Patterns

### System Architecture Diagram

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 OFFLINE TRAINING PIPELINE                              │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────────────┐         ┌─────────────────────────┐                         │
│  │ Kaggle ASL Alphabet   │────────▶│ extract_landmarks.py    │                         │
│  │ (24 static + nothing) │         │ (MediaPipe Tasks Vision)│                         │
│  └───────────────────────┘         └────────────┬────────────┘                         │
│                                                 ▼                                      │
│                                    ┌─────────────────────────┐                         │
│                                    │ Symmetric Hand Mirror   │ (x -> -x, swap Slot 0/1)│
│                                    │ Data Augmentation (D-03)│                         │
│                                    └────────────┬────────────┘                         │
│                                                 ▼                                      │
│  ┌───────────────────────┐         ┌─────────────────────────┐                         │
│  │ export_onnx.py        │◀────────│ train_alphabet.py       │                         │
│  │ (Opset 17, Parity)    │         │ (PyTorch MLP 128->25)   │                         │
│  └──────────┬────────────┘         └─────────────────────────┘                         │
│             ▼                                                                          │
│  frontend/public/models/alphabet_mlp.onnx (~280 KB)                                    │
└────────────────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                CLIENT-SIDE BROWSER RUNTIME                             │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────────────────────────────────────────────┐                             │
│  │ React Main UI Thread                                  │                             │
│  │                                                       │                             │
│  │  ┌────────────────────────┐   ┌────────────────────┐  │                             │
│  │  │ Webcam & MediaPipe     │──▶│ 128-float Tensor   │  │                             │
│  │  │ (useHandLandmarker.ts) │   │ (normalization.ts) │  │                             │
│  │  └────────────────────────┘   └─────────┬──────────┘  │                             │
│  │                                         │                                           │
│  │  ┌────────────────────────┐             │ postMessage (Drop-frame gating D-08)      │
│  │  │ LiveAlphabetCard.tsx   │◀────────────┼───────────┐                               │
│  │  │ - Prominent Letter     │             ▼           │                               │
│  │  │ - Top-3 Runner-ups     │   ┌───────────────────┐ │                               │
│  │  │ - Dynamic Slider (D-04)│   │ Web Worker Thread │ │                               │
│  │  │ - Latency Badge (D-09) │   │ (inference.worker)│ │                               │
│  │  └────────────────────────┘   │                   │ │                               │
│  │                               │ ┌───────────────┐ │ │                               │
│  │                               │ │ Zero-Presence │─┼─┘ (Bypass if flags 63 & 127 = 0)│
│  │                               │ │ Bypass (D-05) │ │                                 │
│  │                               │ └───────┬───────┘ │                                 │
│  │                               │         ▼         │                                 │
│  │                               │ ┌───────────────┐ │                                 │
│  │                               │ │ onnxruntime-  │ │                                 │
│  │                               │ │ web (WASM)    │ │                                 │
│  │                               │ └───────┬───────┘ │                                 │
│  │                               │         ▼         │                                 │
│  │                               │ ┌───────────────┐ │                                 │
│  │                               │ │ Softmax Top-3 │─┴─▶ postMessage(Result)           │
│  │                               │ └───────────────┘                                   │
│  │                               └───────────────────┘                                 │
│  └─────────────────────────────────────────────────────────────────────────────────────┘
```

### Recommended Project Structure
```
asl3/
├── data/
│   ├── features/                      # Extracted landmark numpy archives
│   │   ├── alphabet_train.npz         # 128-float feature matrices + labels
│   │   ├── alphabet_val.npz
│   │   └── alphabet_test.npz
│   └── models/
│       ├── alphabet_mlp.pth           # PyTorch model checkpoint
│       └── alphabet_mlp_metrics.json  # Macro-F1, per-class accuracies
├── scripts/
│   ├── extract_landmarks.py           # Offline landmark feature extractor
│   ├── train_alphabet.py              # PyTorch MLP training script
│   └── export_onnx.py                 # ONNX Opset 17 export & parity check
├── src/
│   └── asl/
│       ├── features/
│       │   └── normalization.py       # Deterministic 128-float normalization [VERIFIED]
│       └── models/
│           └── alphabet_mlp.py        # PyTorch nn.Module architecture definition
├── frontend/
│   ├── public/
│   │   ├── models/
│   │   │   ├── hand_landmarker.task   # MediaPipe model bundle [VERIFIED: 7.8MB]
│   │   │   ├── alphabet_mlp.onnx      # Exported ONNX model (~280 KB)
│   │   │   └── alphabet_classes.json  # Class index mapping [25 classes]
│   │   └── wasm/                      # ONNX Runtime Web & MediaPipe wasm binaries
│   └── src/
│       ├── features/
│       │   └── normalization.ts       # TypeScript normalization [VERIFIED]
│       ├── types/
│       │   ├── landmarks.ts           # 128-float layout types [VERIFIED]
│       │   └── inference.ts           # Worker message & prediction schemas
│       ├── workers/
│       │   └── inference.worker.ts    # Dedicated ONNX Runtime Web WASM worker
│       ├── hooks/
│       │   └── useAlphabetClassifier.ts # Coordination hook with drop-frame gating
│       ├── components/
│       │   ├── LiveAlphabetCard.tsx   # Large letter display + runner-ups
│       │   ├── SensitivitySlider.tsx  # Dynamic confidence threshold slider (0.5-0.9)
│       │   └── LatencyBadge.tsx       # Live CPU latency telemetry badge
│       └── App.tsx                    # Updated dashboard layout (D-07)
└── tests/
    ├── test_alphabet_model.py         # PyTorch model & metric evaluation tests
    ├── test_onnx_export.py            # ONNX checker & PyTorch vs ONNX parity tests
    └── frontend/ (via vitest)
        ├── alphabetClassifier.test.ts # Top-3 decoding, thresholding, idle tests
        └── inferenceWorker.test.ts    # Worker message protocol tests
```

---

### Pattern 1: Symmetric Hand Invariance Augmentation (D-03)

**What:** When a hand is detected, MediaPipe identifies it as either Left or Right. In the 128-float vector layout, Left hands occupy Slot 0 (indices 0..63) and Right hands occupy Slot 1 (indices 64..127). If the training dataset consists predominantly of right-handed signs, the weights connecting Slot 0 to the hidden layer remain unoptimized, leading to poor left-handed accuracy.  
**How to solve:** For every sample extracted:
1. Keep the original sample (e.g. Right hand in Slot 1, Slot 0 zeroed).
2. Generate its mirrored twin: invert the $x$-coordinates ($x \to -x$) while leaving $y$ and $z$ unchanged, and swap the slots (place the mirrored points in Slot 0, zero out Slot 1, set Slot 0 presence flag at index 63 to 1.0, and clear index 127).
**Result:** The neural network learns identical geometric decision boundaries regardless of whether the user signs with their left or right hand.

```python
# scripts/extract_landmarks.py snippet
import numpy as np
from asl.features.normalization import FLOATS_PER_HAND, FLOATS_PER_COORDINATE, POINTS_PER_HAND

def mirror_normalized_tensor(tensor: np.ndarray) -> np.ndarray:
    """
    Reflects normalized coordinates horizontally (x -> -x) and swaps
    Left Hand (Slot 0, indices 0..63) and Right Hand (Slot 1, indices 64..127).
    """
    mirrored = np.zeros_like(tensor)
    
    slot0_present = tensor[63] == 1.0
    slot1_present = tensor[127] == 1.0
    
    # Mirror Slot 0 (Left) into Slot 1 (Right)
    if slot0_present:
        for i in range(POINTS_PER_HAND):
            base_src = i * FLOATS_PER_COORDINATE
            base_dst = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            mirrored[base_dst] = -tensor[base_src]      # Invert x
            mirrored[base_dst + 1] = tensor[base_src + 1] # Preserve y
            mirrored[base_dst + 2] = tensor[base_src + 2] # Preserve z
        mirrored[127] = np.float32(1.0)
        
    # Mirror Slot 1 (Right) into Slot 0 (Left)
    if slot1_present:
        for i in range(POINTS_PER_HAND):
            base_src = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            base_dst = i * FLOATS_PER_COORDINATE
            mirrored[base_dst] = -tensor[base_src]      # Invert x
            mirrored[base_dst + 1] = tensor[base_src + 1] # Preserve y
            mirrored[base_dst + 2] = tensor[base_src + 2] # Preserve z
        mirrored[63] = np.float32(1.0)
        
    return mirrored
```

---

### Pattern 2: Non-Blocking Web Worker with Drop-Frame Backpressure (D-08, D-05)

**What:** Real-time webcams stream at 30 FPS (~33ms per frame). While ONNX evaluation takes only ~1.5ms, garbage collection pauses or background CPU loads could occasionally delay a worker tick. Emitting every single frame without tracking worker completion causes an event queue backlog and latency creep.  
**How to solve:** Maintain an `isBusyRef` boolean flag on the main thread:
1. When a new landmark frame is normalized:
   - Check Zero-Presence Bypass (D-05): if `tensor[63] === 0.0 && tensor[127] === 0.0`, bypass worker and emit Idle immediately.
   - If `isBusyRef.current === true`: drop the frame immediately (do not call `worker.postMessage`).
2. If `isBusyRef.current === false`: set `isBusyRef.current = true` and dispatch tensor to the worker.
3. When the worker responds with `RESULT`: set `isBusyRef.current = false` and update UI state.

```typescript
// frontend/src/hooks/useAlphabetClassifier.ts snippet
import { useEffect, useRef, useState, useCallback } from 'react';
import type { ClassificationResult, WorkerInMessage, WorkerOutMessage } from '../types/inference';

export function useAlphabetClassifier(
  normalizedTensor: Float32Array,
  threshold: number = 0.70
) {
  const workerRef = useRef<Worker | null>(null);
  const isBusyRef = useRef<boolean>(false);
  const [result, setResult] = useState<ClassificationResult>({
    predictedLabel: null,
    confidence: 0,
    runnerUps: [],
    isIdle: true,
    latencyMs: 0,
  });

  useEffect(() => {
    const worker = new Worker(
      new URL('../workers/inference.worker.ts', import.meta.url),
      { type: 'module' }
    );
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent<WorkerOutMessage>) => {
      const msg = e.data;
      if (msg.type === 'RESULT') {
        isBusyRef.current = false;
        setResult(msg.result);
      }
    };

    worker.postMessage({
      type: 'INIT',
      modelUrl: '/models/alphabet_mlp.onnx',
      threshold,
    } satisfies WorkerInMessage);

    return () => worker.terminate();
  }, []);

  // Update threshold dynamically (D-04)
  useEffect(() => {
    workerRef.current?.postMessage({
      type: 'SET_THRESHOLD',
      threshold,
    } satisfies WorkerInMessage);
  }, [threshold]);

  // Frame processing loop with Zero-Presence Bypass (D-05) & Drop-Frame (D-08)
  useEffect(() => {
    const isLeftPresent = normalizedTensor[63] === 1.0;
    const isRightPresent = normalizedTensor[127] === 1.0;

    // D-05: Hardware zero-presence bypass
    if (!isLeftPresent && !isRightPresent) {
      setResult({
        predictedLabel: null,
        confidence: 0,
        runnerUps: [],
        isIdle: true,
        latencyMs: 0,
      });
      return;
    }

    // D-08: Drop-frame backpressure control
    if (isBusyRef.current || !workerRef.current) {
      return; // Drop intermediate frame; worker still processing
    }

    isBusyRef.current = true;
    workerRef.current.postMessage({
      type: 'CLASSIFY',
      tensor: normalizedTensor,
    } satisfies WorkerInMessage);
  }, [normalizedTensor]);

  return result;
}
```

---

### Anti-Patterns to Avoid

- **Synchronous Main Thread Inference:** Running `session.run()` directly inside React render or video frame callback blocks the browser event loop, causing frame stutter and sluggish slider interaction. Always offload inference to `frontend/src/workers/inference.worker.ts`.
- **Neglecting Dynamic Axes in ONNX Export:** Exporting PyTorch models without `dynamic_axes={'input': {0: 'batch_size'}}` bakes the training batch size (e.g. 64) into the model. Client inference with a single frame `[1, 128]` will crash at runtime with a tensor dimension mismatch.
- **Unbounded Class Confusions on Neutral Hands:** Without the `nothing` class or zero-presence gating, an empty video frame ($128 \times 0.0$) evaluated by linear layers computes $W \cdot 0 + b = b$. The bias vector alone will output high confidence for whichever letter has the highest bias (typically 'A' or 'E'). Always enforce the zero-presence bypass (D-05) and map low confidence to Idle/Uncertain (D-04).
- **Hardcoding Class Names in Client Worker:** Hardcoding class arrays separately in Python and TypeScript risks silent index transposition (e.g., swapping 'M' and 'N'). Export `frontend/public/models/alphabet_classes.json` during the ONNX export script so both environments share a single source of truth.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| **Matrix Math in Browser** | Custom JavaScript linear algebra or loop-based matrix multiplication | `onnxruntime-web` (WebAssembly with SIMD) | Custom JS loops take 30–80ms and trigger garbage collection thrashing. `onnxruntime-web` compiles to optimized C++/WASM SIMD executing in < 2ms. |
| **Model Serialization** | Custom JSON weight exporters or manual binary packers | `torch.onnx.export` with Opset 17 | Manual exporters fail on float precision, constant folding, and layer attributes, causing subtle mathematical divergence between training and inference. |
| **Numerically Stable Softmax** | Naive `Math.exp(x) / sum(Math.exp)` in JS | Max-subtracted softmax: $\frac{\exp(x_i - \max(x))}{\sum \exp(x_j - \max(x))}$ | Large positive logits (e.g., > 710) overflow IEEE 754 float to `Infinity`, producing `NaN` confidence values and breaking UI rendering. |
| **Offline Landmark Ingestion** | Custom Python hand detector or OpenCV Haar cascades | MediaPipe Tasks Vision (`hand_landmarker.task`) | Google's pre-trained hand landmarker provides identical 21 3D landmarks as the client browser, ensuring zero training-serving perception skew. |

---

## Common Pitfalls

### Pitfall 1: WASM Binary Resolution Failure in Vite Web Workers
**What goes wrong:** Initializing `onnxruntime-web` inside a Web Worker throws `Failed to init WASM binary: cannot determine script source URL` or returns a 404 HTML fallback.  
**Why it happens:** Vite bundles Web Workers into separate chunks or blob URLs where `import.meta.url` relative path resolution fails to locate `ort-wasm.wasm`.  
**How to avoid:** Explicitly configure `ort.env.wasm.wasmPaths = '/wasm/'` (or `${self.location.origin}/wasm/`) and ensure all `ort-wasm*.wasm` files from `node_modules/onnxruntime-web/dist/` are copied to `frontend/public/wasm/`. Set `ort.env.wasm.numThreads = 1` to prevent SharedArrayBuffer header errors.  
**Warning signs:** Console error `Expected application/wasm but received text/html` or worker failing to emit `READY`.

### Pitfall 2: Asymmetric Hand Preference (Left-Handed Failure)
**What goes wrong:** The classifier performs with > 98% accuracy when tested with a right hand, but drops to < 20% accuracy or outputs constant Idle when tested with a left hand.  
**Why it happens:** In `src/asl/features/normalization.py`, Left hands populate Slot 0 (indices 0..63) and Right hands populate Slot 1 (indices 64..127). The training dataset (Kaggle ASL Alphabet) contains predominantly right-handed poses. Without augmentation, weights for Slot 0 remain unlearned.  
**How to avoid:** Implement Symmetric Hand Invariance Augmentation (D-03) in `scripts/extract_landmarks.py`, reflecting coordinates ($x \to -x$) and swapping Slot 0 and Slot 1 for every training sample.  
**Warning signs:** Validation loss divergence between left-hand and right-hand test fixtures.

### Pitfall 3: PyTorch vs ONNX Numerical Parity Drift
**What goes wrong:** A model achieving 96% validation accuracy in PyTorch produces different or erratic predictions when evaluated in `onnxruntime-web`.  
**Why it happens:** Operator differences, missing `model.eval()`, or float precision rounding discrepancies during export.  
**How to avoid:** Automated parity verification in `scripts/export_onnx.py` asserting that $|y_{\text{pytorch}} - y_{\text{onnx}}| < 10^{-5}$ on 100 random test vectors before saving `alphabet_mlp.onnx`.  
**Warning signs:** PyTorch and ONNX predictions disagreeing on golden test fixtures.

### Pitfall 4: Worker Backpressure Latency Accumulation
**What goes wrong:** Rapid hand movements cause a delay where predictions lag 1–2 seconds behind the user's current hand pose.  
**Why it happens:** Video frames are posted to the worker continuously at 30 FPS without checking if the previous inference has completed, queueing dozens of unhandled messages in the worker's message queue.  
**How to avoid:** Enforce the non-blocking drop-frame strategy (D-08) using an `isBusyRef` flag. If the worker is still computing, drop incoming frames immediately.  
**Warning signs:** Increasing discrepancy between video playback time and prediction display time.

---

## Code Examples

### 1. PyTorch Multi-Layer Perceptron (MLP) Architecture
```python
# src/asl/models/alphabet_mlp.py
import torch
import torch.nn as nn

class AlphabetMLP(nn.Module):
    """
    Lightweight Multi-Layer Perceptron for 24 static ASL letters + 'nothing' (25 classes).
    Input: 128-float deterministic normalized landmark vector.
    Output: 25 unnormalized class logits.
    """
    def __init__(self, input_dim: int = 128, num_classes: int = 25, dropout_rate: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

### 2. ONNX Opset 17 Export with Parity Check
```python
# scripts/export_onnx.py
import json
import torch
import numpy as np
import onnx
import onnxruntime as ort
from asl.models.alphabet_mlp import AlphabetMLP

def export_and_verify(
    checkpoint_path: str,
    onnx_output_path: str,
    classes_json_path: str,
    classes: list[str]
):
    model = AlphabetMLP(input_dim=128, num_classes=len(classes))
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    dummy_input = torch.randn(1, 128, dtype=torch.float32)

    # Export to ONNX Opset 17 with dynamic batch axis
    torch.onnx.export(
        model,
        dummy_input,
        onnx_output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )

    # Validate ONNX graph structure
    onnx_model = onnx.load(onnx_output_path)
    onnx.checker.check_model(onnx_model)

    # Numerical Parity Verification: Compare PyTorch vs ONNX Runtime
    ort_session = ort.InferenceSession(onnx_output_path, providers=["CPUExecutionProvider"])
    test_vectors = np.random.randn(50, 128).astype(np.float32)

    with torch.no_grad():
        torch_out = model(torch.from_numpy(test_vectors)).numpy()

    ort_out = ort_session.run(None, {"input": test_vectors})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    assert max_diff < 1e-5, f"Numerical parity failed! Max diff: {max_diff}"

    # Export shared classes index
    with open(classes_json_path, "w") as f:
        json.dump(classes, f, indent=2)

    print(f"Export successful! Parity verified (< 1e-5). Saved to {onnx_output_path}")
```

### 3. Dedicated Web Worker Inference Engine
```typescript
// frontend/src/workers/inference.worker.ts
import * as ort from 'onnxruntime-web';
import type { WorkerInMessage, WorkerOutMessage, RunnerUpCandidate } from '../types/inference';

// Configure ONNX Runtime Web WASM paths (Pitfall 1)
ort.env.wasm.wasmPaths = '/wasm/';
ort.env.wasm.numThreads = 1; // Single-thread WASM SIMD (prevents COOP/COEP header issues)

let session: ort.InferenceSession | null = null;
let classes: string[] = [];
let currentThreshold: number = 0.70;

// Stable Softmax calculation
function softmax(logits: Float32Array): Float32Array {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

self.onmessage = async (e: MessageEvent<WorkerInMessage>) => {
  const msg = e.data;

  if (msg.type === 'INIT') {
    try {
      currentThreshold = msg.threshold ?? 0.70;
      // Load classes metadata
      const res = await fetch('/models/alphabet_classes.json');
      classes = await res.json();

      // Create ONNX inference session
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

    // D-05: Zero-presence hardware bypass verification in worker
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

      // Rank candidate classes
      const indexed = Array.from(probs).map((prob, idx) => ({ label: classes[idx], prob }));
      indexed.sort((a, b) => b.prob - a.prob);

      const top1 = indexed[0];
      const runnerUps: RunnerUpCandidate[] = indexed.slice(1, 4).map((c) => ({
        label: c.label,
        probability: Math.round(c.prob * 100) / 100,
      }));

      // D-04: Idle/Uncertain thresholding and 'nothing' mapping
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

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| **Keras / TFJS WebGL** | **PyTorch -> ONNX Opset 17 -> `onnxruntime-web` WASM** | 2024–2026 | Direct export pipeline without intermediate format conversion. WASM SIMD executes linear layers 3–5x faster than WebGL shader compile overhead for small models. |
| **Main-Thread Frame Polling** | **Web Worker with Drop-frame Backpressure** | 2024 | Eliminates UI micro-stutters and guarantees zero latency buildup under high system load. |
| **Single-Handed Dataset Training** | **Symmetric Coordinate Augmentation ($x \to -x$)** | 2025–2026 | Eliminates handedness bias; a single lightweight model natively serves both left-handed and right-handed signers. |
| **Static Thresholding (0.50)** | **Dynamic UI Slider (0.50–0.90) + Zero-Presence Gating** | 2026 | Accommodates varying camera quality and lighting conditions while instantly bypassing idle CPU cycles. |

---

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | Kaggle ASL Alphabet dataset at `dataset/ASL_Alphabet_Dataset/asl_alphabet_train` contains sufficient clean samples for 24 static letters + `nothing` [VERIFIED: directory inspected, 29 subfolders present]. | Standard Stack / Training | Low. Folders contain 2,000–3,000 images per class; filtering out J, Z, space, del leaves clean static alphabet. |
| A2 | Single-threaded WASM SIMD in `onnxruntime-web` provides sub-5ms CPU latency without multi-threading. | Standard Stack / Architecture | Low. 69k-parameter MLP requires only ~138k FLOPs per inference, executing in 0.5–2.0ms on modern CPU cores. |
| A3 | Installing `torch`, `mediapipe`, `opencv-python`, and `onnxruntime-web` in this environment requires internet access or local wheel availability. | Environment Availability | High for execution. Sandbox network restrictions must be accommodated by the planner during installation tasks. |

---

## Open Questions

1. **Optimal sample volume per class for offline landmark extraction:**
   - *What we know:* Each class folder contains ~3,000 images (~87,000 total). Extracting landmarks across 87,000 images on CPU can take 30–60 minutes.
   - *Recommendation:* Benchmark `scripts/extract_landmarks.py` on 500 samples per class first, evaluate validation accuracy. If Macro-F1 $\ge 0.95$, keep volume at 1,000–1,500 samples per class to maintain fast iteration and small dataset storage.
2. **Copying ONNX Runtime WASM assets into `frontend/public/wasm/`:**
   - *What we know:* MediaPipe wasm binaries are already in `frontend/public/wasm/`. `onnxruntime-web` also distributes `ort-wasm-simd.wasm` and `ort-wasm.wasm`.
   - *Recommendation:* Add an npm script or build step (`vite-plugin-static-copy` or `cp node_modules/onnxruntime-web/dist/*.wasm public/wasm/`) so the wasm binaries are guaranteed to be present in both dev server and production dist builds.

---

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| **Python** | Offline training, feature extraction, ONNX export | ✓ | 3.12.16 (`.venv/bin/python`) | — |
| **NumPy** | Feature math and normalization parity | ✓ | 1.26.4 | — |
| **Pytest** | Parity and training test suites | ✓ | 9.2.0 | — |
| **Node.js** | Frontend development and build | ✓ | 26.13.1 | — |
| **npm** | Frontend package management | ✓ | 12.2.3 | — |
| **Vitest** | Frontend unit tests | ✓ | 2.1.8 | — |
| **PyTorch (`torch`)** | Model training and ONNX export | ✗ | Needs install | Install via `uv pip install torch` |
| **MediaPipe (Python)** | Offline landmark extraction | ✗ | Needs install | Install via `uv pip install mediapipe` |
| **OpenCV Python** | Image reading for dataset | ✗ | Needs install | Install via `uv pip install opencv-python` |
| **ONNX (Python)** | Model validation and parity | ✗ | Needs install | Install via `uv pip install onnx onnxruntime` |
| **scikit-learn** | Evaluation metrics | ✗ | Needs install | Install via `uv pip install scikit-learn` |
| **`onnxruntime-web`** | Browser WASM CPU inference | ✗ | Needs install | Install via `npm install onnxruntime-web` in `frontend/` |

**Missing dependencies with fallback:**
- Package installations require network access or wheel provisioning. The planner should structure tasks so package installation and verification occur in initial Wave 0 tasks before pipeline execution.

---

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Python Framework | `pytest` 9.2.0 [VERIFIED: .venv pip list] |
| Python Config file | `pyproject.toml` (`[tool.pytest.ini_options]`) [VERIFIED: pyproject.toml:16] |
| Python Quick run command | `pytest tests/test_alphabet_model.py -v` |
| Python Full suite command | `pytest` |
| Frontend Framework | `vitest` 2.1.8 [VERIFIED: frontend/package.json:20] |
| Frontend Config file | `frontend/vite.config.ts` [VERIFIED: frontend/vite.config.ts] |
| Frontend Quick run command | `cd frontend && npx vitest run src/features/__tests__/alphabetClassifier.test.ts` |
| Frontend Full suite command | `cd frontend && npm test -- --run` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| **ALP-01** | PyTorch MLP trains on 25 classes and exports to ONNX Opset 17 with < 1e-5 parity | Unit / Parity | `pytest tests/test_onnx_export.py -v` | ❌ Wave 0 |
| **ALP-01** | Alphabet model achieves Macro-F1 $\ge 0.90$ across 24 static letters + `nothing` | Integration | `pytest tests/test_alphabet_model.py -v` | ❌ Wave 0 |
| **ALP-01** | Frontend inference worker ranks predictions and outputs top-3 candidate runner-ups | Unit | `cd frontend && npx vitest run src/features/__tests__/alphabetClassifier.test.ts` | ❌ Wave 0 |
| **ALP-03** | Idle state emitted when hand presence flags at 63 and 127 are 0.0 (bypass) | Unit | `cd frontend && npx vitest run src/features/__tests__/alphabetClassifier.test.ts` | ❌ Wave 0 |
| **ALP-03** | Predictions with confidence < threshold or predicting `nothing` map to Idle | Unit | `cd frontend && npx vitest run src/features/__tests__/alphabetClassifier.test.ts` | ❌ Wave 0 |
| **DEP-01** | ONNX Runtime Web initializes with `wasm` execution provider and executes tensor forward pass | Integration | `cd frontend && npx vitest run src/workers/__tests__/inference.worker.test.ts` | ❌ Wave 0 |
| **DEP-02** | Web Worker drops intermediate frames when busy without blocking main thread | Unit | `cd frontend && npx vitest run src/hooks/__tests__/useAlphabetClassifier.test.ts` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `pytest tests/test_onnx_export.py` / `cd frontend && npx vitest run`
- **Per wave merge:** Full test suite (`pytest && cd frontend && npm test -- --run`)
- **Phase gate:** Full suite green and verified in live browser before phase completion.

### Wave 0 Gaps
- [ ] `tests/test_alphabet_model.py` — PyTorch MLP evaluation and metrics test suite
- [ ] `tests/test_onnx_export.py` — ONNX model structure verification and PyTorch-vs-ONNX numerical parity assertions
- [ ] `frontend/src/features/__tests__/alphabetClassifier.test.ts` — Candidate ranking, top-3 sorting, sensitivity thresholding, and zero-presence bypass tests
- [ ] `frontend/src/workers/__tests__/inference.worker.test.ts` — Web Worker message lifecycle tests

---

## Security Domain

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| **V5 Input Validation** | Yes | Validate that input tensor is strictly `Float32Array(128)` before feeding into `ort.Tensor` to prevent WebAssembly memory corruption or buffer overrun. Validate threshold range ($0.50 \le t \le 0.90$). |
| **V8 Data Protection / Privacy** | Yes | Strict enforcement of DEP-03: raw camera video frames remain exclusively in local browser RAM and are never serialized or transmitted. Worker receives only 128-float normalized tensors. |
| **V14 Build and Integrity** | Yes | Automated checksum / file verification of exported `alphabet_mlp.onnx` asset. Disallow dynamic script or model injection from unverified remote CDNs. |

### Known Threat Patterns for Stack

| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| **DOM XSS via Model Output** | Tampering / Information Disclosure | All predicted class labels ('A', 'B', etc.) rendered as pure JSX text nodes (`<span>{label}</span>`), never via `dangerouslySetInnerHTML`. |
| **Main Thread CPU DoS** | Denial of Service | Offload all ONNX evaluations to dedicated Web Worker; enforce non-blocking drop-frame backpressure (`isBusyRef`) so slow CPU evaluations cannot freeze UI responsiveness. |
| **Buffer Overflow in WASM Memory** | Tampering | Validate tensor length (`tensor.length === 128`) and type (`instanceof Float32Array`) in worker before creating `ort.Tensor`. |

---

## Sources

### Primary (HIGH confidence)
- `dataset/ASL_Alphabet_Dataset/asl_alphabet_train` — Inspected local image dataset directories containing 29 classes.
- `src/asl/features/normalization.py` — Verified 128-float coordinate math, Slot 0/1 layout, presence flags at 63 and 127. [VERIFIED: lines 1-117]
- `frontend/src/features/normalization.ts` — Verified TypeScript normalization parity implementation. [VERIFIED: lines 1-66]
- `frontend/src/types/landmarks.ts` — Verified constants `FEATURE_VECTOR_SIZE = 128`, `FLOATS_PER_HAND = 64`. [VERIFIED: lines 1-18]
- ONNX Official Specification & PyTorch Export Documentation — Opset 17 dynamic batch axis syntax and constant folding rules. [CITED: onnx.ai]
- Google MediaPipe Tasks Vision Web & Python Documentation — `HandLandmarker` options and `hand_landmarker.task` unified format. [CITED: ai.google.dev]

### Secondary (MEDIUM confidence)
- Microsoft ONNX Runtime Web Documentation & GitHub Issues — WASM binary serving (`ort.env.wasm.wasmPaths = '/wasm/'`) and Vite static asset copying patterns.
- Vite 6 Web Worker Documentation — Standard ESM worker instantiation using `new Worker(new URL(..., import.meta.url), { type: 'module' })`.

---

## Metadata

**Confidence breakdown:**
- Standard Stack: HIGH — Dependencies, versions, and architectures verified against project constraints and codebase.
- Architecture: HIGH — Web Worker offload, drop-frame backpressure, and symmetric mirroring patterns fully grounded.
- Pitfalls: HIGH — WASM binary path issues, handedness bias, and zero-presence bypass documented with concrete mitigations.

**Research date:** 2026-11-25  
**Valid until:** 2026-12-25 (stable ML and WASM stack)
