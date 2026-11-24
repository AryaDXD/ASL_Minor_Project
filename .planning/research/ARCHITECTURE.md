# Architecture Research

**Domain:** Real-Time American Sign Language (ASL) Recognition and English Interpretation
**Researched:** 2026-11-24
**Confidence:** HIGH (Synthesized from official MediaPipe Tasks Vision specifications, ONNX Runtime Web WASM architecture, WLASL/ASL-Citizen benchmarks, and the ASL Interpreter system requirements in `PROJECT.md`)

---

## Standard Architecture

Real-time sign language recognition systems with browser CPU deployment require a hybrid development and runtime architecture:
1. **Offline Training & Research Pipeline (Python / PyTorch / CUDA):** Offline data extraction, deterministic feature normalization, model training (MLP for static letters, GRU/BiLSTM for dynamic gestures and isolated signs), evaluation, and ONNX operator export.
2. **Client-Side Perception & Inference Pipeline (React / TypeScript / Web Workers / WASM):** Live camera capture, on-device hand landmark detection via MediaPipe Tasks Vision JS, deterministic landmark normalization, local ONNX Runtime Web (WASM/CPU) model evaluation, and stateful sequence decoding.
3. **Server-Side Interpretation Service (FastAPI / Pydantic / LLM API):** Secure proxy receiving structured recognition JSON records (never raw video frames) to perform constrained gloss-to-English translation.

### System Overview

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                CLIENT-SIDE BROWSER (CPU)                               │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────────────┐         ┌────────────────────────────────────────────────┐  │
│  │    Main UI Thread     │         │              Web Worker Thread                 │  │
│  │  (React + TypeScript) │         │       (Perception & Inference Engine)          │  │
│  │                       │         │                                                │  │
│  │  ┌─────────────────┐  │ Image-  │  ┌──────────────────┐    ┌──────────────────┐  │  │
│  │  │ Webcam Capture  │──┼─Bitmap─▶│  │ MediaPipe Tasks  │───▶│  Deterministic   │  │  │
│  │  │ (MediaDevices)  │  │(Zero-   │  │ Vision (JS WASM) │    │  Normalization   │  │  │
│  │  └─────────────────┘  │ Copy)   │  └──────────────────┘    └────────┬─────────┘  │  │
│  │           ▲           │         │                                   │            │  │
│  │           │           │         │                                   ▼            │  │
│  │  ┌────────┴────────┐  │         │  ┌──────────────────┐    ┌──────────────────┐  │  │
│  │  │ Video Preview & │  │ Raw     │  │ ONNX Runtime Web │◀───│ Tensor Packager  │  │  │
│  │  │ Landmark Canvas │◀─┼─Points──│  │ (WASM / CPU)     │    │ (Handedness/Mask)│  │  │
│  │  └─────────────────┘  │         │  └────────┬─────────┘    └──────────────────┘  │  │
│  │                       │         └───────────┼────────────────────────────────────┘  │
│  │                       │                     │ Predictions                           │
│  │  ┌────────────────────┴─────────────────────▼─────────────────────────────────────┐  │
│  │  │                 Stateful Sequence Decoder & Buffering Engine                   │  │
│  │  │  ┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐  │  │
│  │  │  │ Rolling Window Voter │  │  FSM Debounce Filter │  │ Dynamic Sign Segmenter│ │  │
│  │  │  └──────────┬───────────┘  └──────────┬───────────┘  └──────────┬───────────┘  │  │
│  │  │             └─────────────────────────┼─────────────────────────┘              │  │
│  │  │                                       ▼                                        │  │
│  │  │                          Fingerspelling & Gloss Buffer                         │  │
│  │  │                         (A-Z text, WLASL100 sequence)                          │  │
│  │  └───────────────────────────────────────┬────────────────────────────────────────┘  │
│  │                                          │                                           │
│  │  ┌───────────────────────────────────────▼────────────────────────────────────────┐  │
│  │  │             Structured Intermediate Record Generator & Review UI               │  │
│  │  │              (User Confirmation, Edit, Undo, Clear, Speak Triggers)            │  │
│  │  └───────────────────────────────────────┬────────────────────────────────────────┘  │
└─────────────────────────────────────────────┼──────────────────────────────────────────┘
                                              │ Structured JSON Payload
                                              │ (POST /api/v1/interpret)
                                              ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                            SERVER-SIDE BACKEND (FastAPI)                               │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────────────┐    ┌──────────────────────┐    ┌─────────────────────────┐  │
│  │  Pydantic Validation  │───▶│ Prompt Construction  │───▶│  LLM Provider Adapter   │  │
│  │  & Rate Limiter       │    │ (Few-Shot Guardrails)│    │  (OpenAI / Claude / etc)│  │
│  └───────────────────────┘    └──────────────────────┘    └────────────┬────────────┘  │
│                                                                        │ API Call       │
│                                                                        ▼ (Secret Key)   │
│                                                           ┌─────────────────────────┐  │
│                                                           │    External LLM API     │  │
│                                                           └─────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| **Webcam Stream Controller** | Manages `MediaDevices.getUserMedia`, stream lifecycle, resolution throttling (640x480 at 30 FPS), device selection, and error handling. | React Hook (`useWebcam`), HTML `<video>` element, and `requestVideoFrameCallback` / `requestAnimationFrame`. |
| **Worker Perception Pipeline** | Offloads visual landmark extraction from the main thread. Receives transferable frames and outputs 21 3D coordinates per hand. | Web Worker wrapping `@mediapipe/tasks-vision` `HandLandmarker` in `VIDEO` mode. |
| **Normalization Engine** | Translates hand landmarks relative to wrist origin and scales by hand size. Encodes presence masks and handedness. | Pure TypeScript utility module with zero dependencies; strictly mirrored in Python (`asl.features.normalization`). |
| **Cross-Language Parity Rig** | Validates numerical consistency ($< 10^{-5}$ tolerance) between Python preprocessing and browser TypeScript normalization. | Automated test suite with fixed JSON test fixture tensors executed via `pytest` and `vitest`. |
| **Static Alphabet Classifier** | Computes class probabilities for static A–Z letters from single-frame normalized hand features. | `onnxruntime-web` running an exported Multi-Layer Perceptron (MLP) on the WASM CPU execution provider. |
| **Temporal Gesture Classifier** | Processes temporal sequence windows ($T \times F$) to classify dynamic letters (J, Z) and isolated signs (WLASL100). | `onnxruntime-web` running an exported GRU or BiLSTM model on WASM CPU. |
| **Stateful Sequence Decoder** | Suppresses frame jitter, votes across rolling windows, enforces hold-duration thresholds, and handles duplicate suppression. | Finite State Machine (FSM) class maintaining circular buffers, debounce timers, and refractory periods. |
| **Structured Record Generator** | Packages verified letter sequences or gloss items into a strictly validated intermediate JSON schema. | TypeScript interfaces matching backend Pydantic models (`InterpretationRequest`). |
| **FastAPI Backend Proxy** | Protects LLM API credentials, enforces rate limits, validates incoming recognition records, and formats prompt context. | Python FastAPI application with Pydantic v2 schemas and HTTP client. |
| **Constrained LLM Interpreter** | Translates ASL gloss sequences / fingerspelled text into fluent natural English without hallucinating or inventing missing signs. | Few-shot system prompt with low temperature ($\le 0.3$) calling LLM provider with fallback handling. |

---

## Recommended Project Structure

```
asl-interpreter/
├── .planning/                       # GSD planning directory & phase artifacts
│   ├── research/                    # Domain research (ARCHITECTURE, STACK, etc.)
│   └── PROJECT.md                   # Core project specification and status
├── docs/                            # Architectural & academic documentation
│   ├── dataset_cards/               # DATASET_CARD.md for Kaggle, WLASL, ASL Citizen
│   ├── parity_specification.md      # Mathematical definition of feature normalization
│   └── evaluation_protocol.md       # Protocols for CER, WER, latency, and signer splits
├── data/                            # Local datasets (Git-ignored)
│   ├── raw/                         # Raw downloads (Kaggle ASL Alphabet, WLASL videos)
│   ├── interim/                     # Extracted landmarks (JSON/HDF5/NumPy)
│   └── processed/                   # Split datasets ready for training
├── models/                          # Exported ONNX models and checkpoints
│   ├── alphabet_mlp.onnx            # Static A-Z alphabet classifier
│   ├── dynamic_letters.onnx         # Temporal classifier for J and Z
│   ├── isolated_signs_wlasl.onnx    # Temporal classifier for WLASL100
│   └── model_metadata.json          # Input shapes, class maps, normalization params
├── src/                             # Python offline training and research package
│   └── asl/
│       ├── __init__.py
│       ├── preprocessing/           # Video and image loading, frame sampling
│       ├── features/                # MediaPipe Python extraction & normalization
│       │   ├── extract.py
│       │   └── normalization.py     # Reference math for parity checks
│       ├── datasets/                # PyTorch Dataset & DataLoader implementations
│       ├── models/                  # PyTorch model definitions (MLP, GRU, BiLSTM)
│       ├── training/                # Training loops, loss functions, optimizers
│       ├── evaluation/              # Confusion matrices, per-class F1, CER/WER
│       ├── export/                  # PyTorch to ONNX exporter and dynamic axes config
│       └── utils/                   # Config, logging, seed initialization
├── scripts/                         # Standalone Python automation scripts
│   ├── extract_landmarks.py         # Batch landmark extraction on raw datasets
│   ├── train_alphabet.py            # Train static alphabet MLP
│   ├── train_temporal.py            # Train dynamic/sign GRU
│   ├── export_onnx.py               # Export checkpoints to ONNX with validation
│   └── verify_parity.py             # Export golden reference vectors for JS tests
├── backend/                         # FastAPI LLM interpretation service
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI entry point & CORS configuration
│   │   ├── config.py                # Environment variables (API keys, allowed origins)
│   │   ├── schemas.py               # Pydantic models for incoming recognition records
│   │   ├── prompt.py                # Guardrailed few-shot prompt templates
│   │   └── services/
│   │       ├── llm_service.py       # LLM provider client (OpenAI / Anthropic / local)
│   │       └── validator.py         # Output post-processing & hallucination detection
│   ├── tests/                       # Backend endpoint unit and integration tests
│   ├── requirements.txt             # FastAPI, uvicorn, pydantic, openai, httpx
│   └── .env.example                 # Template for secret API keys
├── frontend/                        # React + TypeScript client application
│   ├── public/                      # Static assets
│   │   ├── models/                  # ONNX model files served statically
│   │   │   ├── alphabet_mlp.onnx
│   │   │   └── isolated_signs.onnx
│   │   └── wasm/                    # MediaPipe and ONNX WASM binaries
│   ├── src/
│   │   ├── components/              # UI components
│   │   │   ├── CameraFeed.tsx       # Webcam display with landmark canvas overlay
│   │   │   ├── PredictionDisplay.tsx# Real-time class, confidence, and FPS meters
│   │   │   ├── BufferControls.tsx   # Text buffer, SPACE, DELETE, CLEAR, CONFIRM
│   │   │   ├── TranslationView.tsx  # Gloss display side-by-side with English text
│   │   │   └── SettingsModal.tsx    # Device selection, confidence thresholds
│   │   ├── hooks/                   # Custom React hooks
│   │   │   ├── useWebcam.ts         # MediaDevices stream management
│   │   │   └── useInferenceWorker.ts# Web Worker message dispatch and lifecycle
│   │   ├── workers/                 # Web Worker code (isolated thread)
│   │   │   ├── inference.worker.ts  # MediaPipe + ONNX Runtime Web WASM loop
│   │   │   └── workerTypes.ts       # Message contracts between main and worker
│   │   ├── core/                    # Pure TypeScript logic (unit-tested)
│   │   │   ├── normalization.ts     # Landmark translation & scaling (parity rig)
│   │   │   ├── sequenceDecoder.ts   # FSM debouncer, voting window, refractory timer
│   │   │   └── signBuffer.ts        # Bounded temporal queue for isolated signs
│   │   ├── services/                # API communication
│   │   │   └── translationApi.ts    # HTTP client calling FastAPI backend
│   │   ├── types/                   # Shared TypeScript interfaces
│   │   │   └── asl.ts               # Landmark, prediction, and intermediate schemas
│   │   ├── App.tsx                  # Main layout and mode selector
│   │   └── main.tsx                 # React DOM mount point
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
└── tests/                           # Project-wide cross-boundary integration tests
    ├── test_normalization_parity.py # Verifies Python against exported golden vectors
    └── fixtures/                    # Shared input/output landmark arrays for parity
        ├── raw_hand_sample.json
        └── normalized_hand_sample.json
```

### Structure Rationale

- **Decoupled Training (`src/asl/`) and Deployment (`frontend/`):** PyTorch and CUDA dependencies remain strictly in Python for rapid model experimentation and training on the developer laptop's NVIDIA GPU. The browser deployment artifact is strictly an ONNX file and TypeScript logic, eliminating Python runtime dependencies for end users.
- **Dedicated Web Worker (`frontend/src/workers/`):** Both MediaPipe vision tasks and ONNX Runtime Web WASM computation are bundled inside a Web Worker. This isolates the heavy CPU mathematical workload from the React UI thread, preventing dropped frames or UI stutter during recognition.
- **Isolated Backend Service (`backend/`):** Keeps LLM API credentials completely off the client machine. The backend acts as a security boundary and semantic validator, accepting only structured JSON and rejecting raw camera streaming.
- **Shared Test Fixtures (`tests/fixtures/`):** Acts as the contract bridge between Python and TypeScript. Ensures the mathematical normalization code in `src/asl/features/normalization.py` and `frontend/src/core/normalization.ts` remain byte-for-byte consistent.

---

## Architectural Patterns

### Pattern 1: Perception-Inference Decoupled Web Worker Pipeline with Zero-Copy Transfer

**What:** Offloading both MediaPipe landmark extraction and ONNX model evaluation to a dedicated background Web Worker, communicating with the React UI thread using transferable `ImageBitmap` objects and strict frame-skipping backpressure.
**When to use:** In browser computer vision applications where camera capture runs at 30–60 FPS, but combined landmark detection and neural network inference takes 15–35ms on CPU.
**Trade-offs:** Eliminates UI thread jank and keeps controls responsive at 60 FPS. Requires handling asynchronous worker communication and frame dropping when CPU load increases.

**Implementation Architecture:**
```typescript
// frontend/src/workers/workerTypes.ts
export type WorkerInMessage =
  | { type: 'INIT'; modelUrl: string; wasmPath: string }
  | { type: 'PROCESS_FRAME'; frame: ImageBitmap; timestamp: number };

export type WorkerOutMessage =
  | { type: 'READY' }
  | { type: 'FRAME_PROCESSED'; landmarks: Float32Array | null; prediction: PredictionResult | null; latencyMs: number };

export interface PredictionResult {
  label: string;
  confidence: number;
  allProbabilities: number[];
}
```

```typescript
// Main UI Thread (React Hook snippet)
// frontend/src/hooks/useInferenceWorker.ts
import { useEffect, useRef, useState, useCallback } from 'react';
import type { WorkerInMessage, WorkerOutMessage } from '../workers/workerTypes';

export function useInferenceWorker() {
  const workerRef = useRef<Worker | null>(null);
  const isBusyRef = useRef<boolean>(false);
  const [latestResult, setLatestResult] = useState<WorkerOutMessage | null>(null);

  useEffect(() => {
    const worker = new Worker(
      new URL('../workers/inference.worker.ts', import.meta.url),
      { type: 'module' }
    );
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<WorkerOutMessage>) => {
      const msg = event.data;
      if (msg.type === 'FRAME_PROCESSED') {
        isBusyRef.current = false; // Worker completed; ready for next frame
        setLatestResult(msg);
      }
    };

    worker.postMessage({
      type: 'INIT',
      modelUrl: '/models/alphabet_mlp.onnx',
      wasmPath: '/wasm/'
    } satisfies WorkerInMessage);

    return () => worker.terminate();
  }, []);

  const sendFrame = useCallback(async (videoElement: HTMLVideoElement) => {
    // Backpressure control: drop frame if worker is still computing
    if (!workerRef.current || isBusyRef.current || videoElement.readyState < 2) {
      return;
    }

    isBusyRef.current = true;
    // Zero-copy transfer: create ImageBitmap directly from HTMLVideoElement
    const bitmap = await createImageBitmap(videoElement);
    workerRef.current.postMessage(
      { type: 'PROCESS_FRAME', frame: bitmap, timestamp: performance.now() },
      [bitmap] // Transfer ownership to worker (zero-copy memory transfer)
    );
  }, []);

  return { sendFrame, latestResult };
}
```

---

### Pattern 2: Dual-Phase Landmark Normalization with Cross-Language Parity Rig

**What:** A deterministic mathematical pipeline that transforms 21 MediaPipe 3D hand coordinates $(x, y, z)$ into translation-invariant, scale-invariant feature tensors. It translates points relative to the wrist origin (Landmark 0) and normalizes scale by the maximum Euclidean distance from the wrist to any joint. Handedness and presence masks are explicitly appended.
**When to use:** Mandatory for landmark-based classification to prevent models from overfitting to hand position in the video frame or camera distance, and critical for preventing training-serving skew between Python PyTorch models and JavaScript ONNX Runtime Web.
**Trade-offs:** Translation and scale invariance are guaranteed, while natural hand orientation (roll/pitch/yaw) is preserved because ASL phonemes (e.g., G vs. Q, or D vs. Z) rely on orientation. Requires keeping Python and TypeScript implementations mathematically identical.

```typescript
// frontend/src/core/normalization.ts
export interface RawLandmark {
  x: number; // [0, 1] normalized image coordinate
  y: number; // [0, 1] normalized image coordinate
  z: number; // depth estimate
}

export function normalizeHandLandmarks(
  landmarks: RawLandmark[] | null,
  isRightHand: boolean
): Float32Array {
  // Output feature vector: 63 coordinates (21 * 3) + 1 handedness + 1 presence mask = 65 values
  const featureVector = new Float32Array(65);

  if (!landmarks || landmarks.length !== 21) {
    // Return zeros with presence mask = 0.0
    return featureVector;
  }

  // 1. Translation: Wrist (index 0) becomes origin (0, 0, 0)
  const wrist = landmarks[0];
  const translated = new Array<{ x: number; y: number; z: number }>(21);
  let maxDistance = 0.0;

  for (let i = 0; i < 21; i++) {
    const dx = landmarks[i].x - wrist.x;
    const dy = landmarks[i].y - wrist.y;
    const dz = landmarks[i].z - wrist.z;
    translated[i] = { x: dx, y: dy, z: dz };

    // Calculate Euclidean distance to find scale factor
    const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (dist > maxDistance) {
      maxDistance = dist;
    }
  }

  // 2. Scale Normalization: Divide by maximum distance
  const scale = maxDistance > 1e-6 ? 1.0 / maxDistance : 1.0;

  for (let i = 0; i < 21; i++) {
    featureVector[i * 3]     = translated[i].x * scale;
    featureVector[i * 3 + 1] = translated[i].y * scale;
    featureVector[i * 3 + 2] = translated[i].z * scale;
  }

  // 3. Metadata encoding
  featureVector[63] = isRightHand ? 1.0 : 0.0; // Handedness
  featureVector[64] = 1.0;                     // Presence mask (1.0 = valid hand)

  return featureVector;
}
```

---

### Pattern 3: Finite State Machine (FSM) Fingerspelling Buffer with Temporal Voting & Refractory Cooldown

**What:** A 4-state state machine managing letter commitment. It eliminates frame-by-frame flickering by maintaining a circular buffer of predictions, demanding a stable consensus over consecutive frames, locking to prevent repeated character emission while a sign is held, and requiring a transition or refractory cooldown before committing subsequent letters.
**When to use:** Real-time fingerspelling decoding from continuous video streams where raw classifier output flickers during hand transitions.
**Trade-offs:** Adds ~150–200ms commit latency (imperceptible to signers), which is strictly necessary to prevent character flood and false positives.

```
                  ┌───────────────┐
                  │     IDLE      │◀──────────────────────────────┐
                  │ (Waiting/Rest)│                               │
                  └───────┬───────┘                               │
                          │ Hand detected &                       │ Hand removed
                          │ Conf > Threshold                      │ or Cleared
                          ▼                                       │
                  ┌───────────────┐                               │
                  │   CANDIDATE   │                               │
                  │  (Debouncing) ├──▶[Consensus Fails]───────────┤
                  └───────┬───────┘                               │
                          │ Consecutive frames >= Stability_Limit │
                          ▼                                       │
                  ┌───────────────┐                               │
                  │     EMIT      │                               │
                  │ (Commit Char) │                               │
                  └───────┬───────┘                               │
                          │ Push to text buffer                   │
                          ▼                                       │
                  ┌───────────────┐                               │
                  │ LOCKED / HOLD │                               │
                  │ (Suppress Dup)├────[Sign changes or blanks]───┘
                  └───────────────┘
```

**Implementation Pattern:**
```typescript
// frontend/src/core/sequenceDecoder.ts
export interface DecoderConfig {
  confidenceThreshold: number; // e.g. 0.80
  stabilityFrames: number;     // e.g. 6 consecutive matching frames (~200ms at 30 FPS)
  cooldownFrames: number;      // e.g. 4 frames of neutral/transition before same letter can re-emit
}

export type FSMState = 'IDLE' | 'CANDIDATE' | 'LOCKED';

export class FingerspellingDecoder {
  private state: FSMState = 'IDLE';
  private candidateChar: string | null = null;
  private candidateCount: number = 0;
  private lockedChar: string | null = null;
  private cooldownCounter: number = 0;

  constructor(private config: DecoderConfig) {}

  public processFrame(label: string, confidence: number): string | null {
    // 1. Confidence gating: Low confidence or "NOTHING" treated as neutral/transition
    if (confidence < this.config.confidenceThreshold || label === 'NOTHING' || label === 'UNKNOWN') {
      if (this.state === 'LOCKED') {
        this.cooldownCounter++;
        if (this.cooldownCounter >= this.config.cooldownFrames) {
          this.state = 'IDLE';
          this.lockedChar = null;
          this.cooldownCounter = 0;
        }
      } else {
        this.resetCandidate();
      }
      return null;
    }

    // 2. State handling
    switch (this.state) {
      case 'IDLE':
        this.candidateChar = label;
        this.candidateCount = 1;
        this.state = 'CANDIDATE';
        return null;

      case 'CANDIDATE':
        if (label === this.candidateChar) {
          this.candidateCount++;
          if (this.candidateCount >= this.config.stabilityFrames) {
            // Stability achieved: Commit character
            const committed = this.candidateChar;
            this.state = 'LOCKED';
            this.lockedChar = committed;
            this.cooldownCounter = 0;
            return committed;
          }
        } else {
          // Jitter detected: switch candidate
          this.candidateChar = label;
          this.candidateCount = 1;
        }
        return null;

      case 'LOCKED':
        // Prevent duplicate insertion while user holds the same sign
        if (label !== this.lockedChar) {
          // Hand started forming a new letter
          this.candidateChar = label;
          this.candidateCount = 1;
          this.state = 'CANDIDATE';
        }
        return null;
    }
  }

  private resetCandidate(): void {
    this.candidateChar = null;
    this.candidateCount = 0;
    this.state = 'IDLE';
  }

  public reset(): void {
    this.resetCandidate();
    this.lockedChar = null;
    this.cooldownCounter = 0;
    this.state = 'IDLE';
  }
}
```

---

### Pattern 4: Structured Intermediate JSON Boundary Before LLM Interpretation

**What:** Visual classification models never send raw predictions directly into a conversational prompt. Instead, the sequence decoder builds a typed, versioned intermediate record (`InterpretationPayload`). The user reviews and verifies this record in the UI, and only upon explicit submission does the frontend send it to the FastAPI backend.
**When to use:** Integrating perceptual vision models with generative language models to guarantee auditability, prevent unprompted API billing, and eliminate LLM hallucinations.
**Trade-offs:** Adds an intentional user interaction step before English translation; prevents the LLM from fabricating signs that were never recognized.

**Payload Schema Definition:**
```json
{
  "version": "1.0",
  "sessionId": "sess_894f2b1a",
  "timestamp": "2026-11-24T12:45:00.000Z",
  "recognitionMode": "isolated_sign_sequence",
  "sourceSequence": [
    { "token": "TEACHER", "confidence": 0.94, "timestampMs": 1200 },
    { "token": "BOOK", "confidence": 0.89, "timestampMs": 2400 },
    { "token": "GIVE-ME", "confidence": 0.92, "timestampMs": 3700 }
  ],
  "rawGlossText": "TEACHER BOOK GIVE-ME",
  "userEdited": false
}
```

**FastAPI Guardrailed Endpoint:**
```python
# backend/app/main.py
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List
import os

app = FastAPI(title="ASL Gloss-to-English Interpretation Service")

class SignToken(BaseModel):
    token: str = Field(..., max_length=50)
    confidence: float = Field(..., ge=0.0, le=1.0)
    timestampMs: int

class InterpretationRequest(BaseModel):
    version: str = "1.0"
    recognitionMode: str
    sourceSequence: List[SignToken]
    rawGlossText: str = Field(..., max_length=500)
    userEdited: bool = False

class InterpretationResponse(BaseModel):
    originalGlosses: str
    interpretedEnglish: str
    confidenceNote: str

CONSTRAINED_SYSTEM_PROMPT = """You are an ASL linguistic interpreter. You receive a sequence of recognized ASL glosses or fingerspelled words.
Your job is to produce a single, natural, grammatically correct English sentence that faithfully conveys the meaning.

Rules:
1. Do NOT invent concepts, objects, or actions not present in the gloss sequence.
2. If the gloss sequence is fragmented or ambiguous, provide the most conservative literal interpretation.
3. Mark any uncertain or low-confidence components with [brackets].
4. Return ONLY the translated English sentence, with no conversational filler or preambles."""

@app.post("/api/v1/interpret", response_model=InterpretationResponse)
async def interpret_glosses(payload: InterpretationRequest):
    if not payload.sourceSequence or not payload.rawGlossText.strip():
        raise HTTPException(status_code=400, detail="Empty recognition sequence")

    # Construct strictly formatted prompt
    user_message = f"ASL Glosses: {payload.rawGlossText}"

    # Call LLM client (e.g. OpenAI/Anthropic/Local vLLM via secure backend client)
    # Output is validated and returned
    interpreted_text = await call_llm_provider(
        system_prompt=CONSTRAINED_SYSTEM_PROMPT,
        user_prompt=user_message,
        temperature=0.2  # Low temperature to suppress hallucination
    )

    return InterpretationResponse(
        originalGlosses=payload.rawGlossText,
        interpretedEnglish=interpreted_text,
        confidenceNote="Interpreted using constrained prompt"
    )
```

---

### Pattern 5: Bounded-Clip Sliding Queue for Isolated Sign Temporal Recognition

**What:** Isolated signs (e.g., WLASL100) are temporal gestures spanning 30–60 frames (1–2 seconds). Rather than classifying continuously on every single frame, the system maintains a sliding circular buffer of normalized landmark frames ($T \times 65$). An inference trigger—either automatic based on hand motion energy/pause detection or manual via a "Record Sign" button—extracts a fixed-length window, samples/interpolates to $T=30$ frames, and executes the ONNX temporal model.
**When to use:** Isolated sign vocabulary recognition where signs cannot be recognized from a single static handshape.
**Trade-offs:** Avoids continuous heavy sequential inference on CPU; guarantees bounded compute load.

---

## Data Flow

### Request & Processing Flow

```
Live Webcam Video
       │ (30 FPS)
       ▼
HTMLVideoElement
       │
       ▼ (createImageBitmap, Zero-Copy Transfer)
Web Worker Thread
       │
       ▼
MediaPipe Tasks Vision JS (HandLandmarker WASM)
       │
       ▼ Raw 3D Landmarks (21 points × 3 coords + handedness)
Deterministic Normalizer (Wrist origin shift + scale factor)
       │
       ▼ Normalized Tensor [1, 65] (Static) or [1, 30, 65] (Temporal)
ONNX Runtime Web (WASM / CPU Execution Provider)
       │
       ▼ Raw Softmax Class Probabilities
FSM Sequence Decoder (Sliding window voting + hold threshold + refractory cooldown)
       │
       ▼ Committed Letter / Sign Token
Main Thread React State (Zustand / Context)
       │
       ▼ (User Review & "Translate" Trigger)
FastAPI Backend (/api/v1/interpret)
       │
       ▼ (Secure API Key + Guardrailed System Prompt)
LLM Provider API
       │
       ▼ English Interpretation
Rendered UI & Optional Web Speech API (TTS)
```

### State Management

```
┌────────────────────────────────────────────────────────────────────────┐
│                        CLIENT REACT STATE STORE                        │
├────────────────────────────────────────────────────────────────────────┤
│  Device State:       cameraActive, selectedDeviceId, cameraResolution  │
│  Perception State:   workerReady, fps, inferenceLatencyMs, handsDetected│
│  Current Frame:      activeCandidateLabel, activeCandidateConfidence   │
│  Decoded Buffer:     letterSequence: string[], activeWord: string      │
│  Gloss Sequence:     glossItems: Array<{ token, confidence, time }>    │
│  Interpretation:     englishSentence, translationStatus, errorMessage  │
└────────────────────────────────────────────────────────────────────────┘
```

### Key Data Flows

1. **Real-time Frame-to-Landmark Pipeline:**
   - Source: `HTMLVideoElement` in the React frontend.
   - Mechanism: Frame transfer via `requestVideoFrameCallback` passing `ImageBitmap` to the Web Worker.
   - Backpressure: If the worker is busy processing the previous frame, the incoming frame is dropped without queue buildup.
   - Frequency: 30 FPS capture, ~20–30 FPS processing depending on CPU speed.

2. **Landmark-to-Decoded-Letter Pipeline:**
   - Source: Web Worker MediaPipe output.
   - Processing: Landmark points are translated and scaled into a 65-dimensional vector and evaluated by `alphabet_mlp.onnx` via ONNX Runtime Web WASM.
   - Output: Class label and probability passed to `FingerspellingDecoder` FSM.
   - Frequency: ~30 evaluations per second; characters committed only when held stably for $\ge 6$ frames (~200ms).

3. **Bounded-Clip-to-Isolated-Sign Pipeline:**
   - Source: Circular queue of the last 60 normalized frames stored in memory.
   - Trigger: Sign boundary event (user presses spacebar / manual capture button, or motion stillness detector triggers).
   - Processing: 30-frame interpolated sub-array passed to `isolated_signs.onnx` (BiLSTM/GRU).
   - Output: Predicted WLASL gloss token appended to the gloss sequence buffer.

4. **Gloss-to-English Interpretation Pipeline:**
   - Source: Verified gloss sequence in the frontend UI.
   - Trigger: User taps "Interpret" button.
   - Network Request: HTTPS `POST /api/v1/interpret` with `InterpretationRequest` JSON.
   - Server Action: FastAPI validates payload, attaches secret LLM API key, invokes provider API with constrained prompt, validates response, and returns `InterpretationResponse`.
   - Latency: ~500–1200ms (LLM generation time).

---

## Suggested Build Order (Component Dependencies)

To ensure zero blocked workflows and rapid validation of core risks, the architecture enforces a strict bottom-up dependency ordering:

```
┌────────────────────────────────────────────────────────┐
│  Phase 1: Foundation, Webcam & MediaPipe JS Prototype  │
│  (Verify camera access, browser landmark extraction)   │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 2: Deterministic Normalization & Parity Rig     │
│  (Implement identical math in Py & TS; parity tests)   │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 3: Offline Dataset Extraction & PyTorch Baseline│
│  (Extract landmarks on Kaggle ASL; train MLP & eval)   │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 4: ONNX Export & Browser WASM CPU Inference     │
│  (Export MLP to ONNX; verify ONNX Runtime Web on CPU)  │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 5: Stateful Fingerspelling Buffer & FSM Decoder │
│  (Debounce, voting window, SPACE/DEL/CLEAR, words)     │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 6: Dynamic Letters (J/Z) & Isolated Signs (WLASL)│
│  (Temporal sequence buffer, GRU model, clip inference) │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 7: Structured Intermediate JSON & FastAPI LLM   │
│  (Backend proxy, constrained prompt, interpretation)   │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│  Phase 8: Integrated UI, Accessibility & Final Profiling│
│  (End-to-end integration, CER/WER, latency reporting)  │
└────────────────────────────────────────────────────────┘
```

### Build Order Rationale & Dependencies

1. **Phase 1 before any model training:** If the browser cannot run MediaPipe Tasks Vision JS reliably on CPU, the entire deployment thesis fails. Establishing camera capture and landmark extraction in the browser first de-risks the client runtime early.
2. **Phase 2 (Parity Rig) before Model Training:** Normalization math must be finalized *before* generating training tensors. If normalization changes later, all trained models must be discarded and re-trained.
3. **Phase 3 & 4 (Static Model & ONNX Browser Runtime):** Establishes the perception-to-inference loop. Proves that PyTorch weights running on an NVIDIA GPU can be exported to ONNX and run on browser CPU WASM with identical predictions.
4. **Phase 5 (Buffer FSM) before Temporal Signs:** Decoding logic and word assembly from static letters provides immediate interactive utility and tests the human-computer interaction patterns before introducing temporal complexity.
5. **Phase 6 (Temporal Models):** Dynamic letters (J, Z) and WLASL100 isolated signs introduce temporal sequence buffering ($T \times 65$), building upon the stable single-frame feature extraction pipeline.
6. **Phase 7 (LLM Service) after Recognition is Stable:** The LLM interpreter depends entirely on having clean, structured recognition sequences. Building the LLM endpoint early without reliable input data risks building against synthetic or unrealistic gloss distributions.
7. **Phase 8 (Final Hardening & Evaluation):** Benchmarks CER, WER, latency, and CPU load on independent test signers across target browsers.

---

## Scaling Considerations

| Scale | Architecture Adjustments |
|-------|--------------------------|
| **0–1k users (Academic / Demo)** | Pure client-side browser execution. Zero cloud compute costs for computer vision (runs 100% on client CPU). FastAPI backend deployed as a single lightweight container (e.g., Render / Fly.io / local Uvicorn) forwarding LLM requests directly to provider API. |
| **1k–100k users** | Client-side perception continues to scale with zero marginal compute cost. Static assets (`.onnx` models, `.wasm` files) offloaded to global CDN (Cloudflare / AWS CloudFront). FastAPI backend scaled horizontally behind Nginx reverse proxy with Redis caching for frequent gloss sequences to slash LLM API billing. |
| **100k+ users** | Global CDN for models and web assets. Multi-region backend deployment with token bucket rate limiting. Replace commercial LLM API with self-hosted open-weights models (e.g., Llama-3-8B-Instruct or Mistral-7B on vLLM cluster) for fixed infrastructure cost and predictable latency. |

### Scaling Priorities

1. **First Bottleneck: Browser Main-Thread Jank:**
   - *Problem:* Running MediaPipe and ONNX WASM on the main JavaScript thread causes UI controls to freeze and drops webcam preview frames.
   - *Mitigation:* Web Worker architecture with zero-copy `ImageBitmap` transfers and frame dropping under heavy load.
2. **Second Bottleneck: LLM API Cost and Latency:**
   - *Problem:* Users repeatedly translating common sign sequences (e.g., "HELLO", "THANK YOU", "HOW ARE YOU") triggers expensive, slow LLM completions.
   - *Mitigation:* Exact-match in-memory/Redis cache on the FastAPI backend for gloss sequence hashes; static dictionary lookup for standard single-sign phrases before invoking the LLM.

---

## Anti-Patterns to Avoid

### Anti-Pattern 1: Streaming Raw Webcam Video to Backend for ML/LLM
**What people do:** Streaming base64-encoded webcam frames over WebSockets or HTTP POST to a Python server or multimodal LLM (e.g., GPT-4V / Gemini) for frame-by-frame processing.
**Why it's wrong:**
- Severe privacy violation: live camera video leaves the user's local machine.
- High network bandwidth requirements: streaming 30 FPS video requires megabits per second of continuous upstream bandwidth.
- Unusable latency: network roundtrips add 200–800ms of lag, destroying real-time interactive feedback.
- Unsustainable server costs: hosting GPU inference servers for hundreds of concurrent video streams is cost-prohibitive.
**Do this instead:** Run MediaPipe Tasks Vision and ONNX Runtime Web client-side on browser CPU. The backend only receives lightweight, structured text/gloss records when the user requests an interpretation.

### Anti-Pattern 2: Appending Letters on Every Video Frame
**What people do:** Writing naive logic like `if (prediction === 'A') buffer += 'A'` inside the 30 FPS camera loop.
**Why it's wrong:** Holding the letter 'A' for just 1 second appends 30 consecutive 'A's (`AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA`). Transitional hand movements between signs produce garbage letters.
**Do this instead:** Use the Finite State Machine (FSM) pattern with a temporal voting window (e.g., 6 consecutive frames of consensus), hold locking (suppress duplicates until hand relaxes or changes), and explicit SPACE/DELETE/CLEAR gestures.

### Anti-Pattern 3: Training-Serving Normalization Mismatch
**What people do:** Implementing feature normalization in Python using NumPy during training, but writing a slightly different normalization algorithm in TypeScript for the browser (e.g., normalizing by bounding box width/height instead of Euclidean joint distance, or omitting wrist origin translation).
**Why it's wrong:** The neural network suffers catastrophic feature distribution drift. A model with 98% accuracy in PyTorch drops to near 0% in the browser, with no error messages or runtime crashes.
**Do this instead:** Establish a Cross-Language Parity Rig before training. Create fixed golden test fixtures (`raw_landmarks.json` and `expected_normalized.json`) and enforce automated parity tests in both Python (`pytest`) and TypeScript (`vitest`) with tolerance $< 10^{-5}$.

### Anti-Pattern 4: Unconstrained LLM Hallucination of Sign Meaning
**What people do:** Feeding noisy frame predictions into an LLM with open-ended prompts like *"Translate what this signer is saying."*
**Why it's wrong:** Generative LLMs hallucinate plausible-sounding conversational English, fabricating entire sentences that the signer never articulated and masking severe visual recognition failures.
**Do this instead:** Use an intermediate JSON schema with confidence scores and token timestamps. Enforce strict system prompt guardrails instructing the LLM to provide conservative, literal interpretations, explicitly flag low-confidence tokens in brackets, and display the original recognized glosses side-by-side with the English output.

### Anti-Pattern 5: Aggressive Full 3D Rotation Normalization
**What people do:** Normalizing hand landmarks so the wrist-to-middle-finger vector is always rotated to point strictly upward $(0, 1, 0)$ in an attempt to achieve orientation invariance.
**Why it's wrong:** In American Sign Language, orientation is a fundamental phonemic parameter. Rotating the hand destroys the distinction between letters like **G** (index pointing sideways) and **D** (index pointing up), or **P** (hand pointing down) and **K** (hand pointing up).
**Do this instead:** Apply translation normalization (wrist origin at $(0,0,0)$) and scale normalization (maximum joint distance $= 1.0$), but retain coordinate orientation and relative vector angles.

---

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| **LLM Provider API** (OpenAI / Anthropic / Groq) | Server-to-server HTTPS REST client via FastAPI backend (`openai` / `httpx`). | Never expose API keys to client-side JavaScript. Store credentials in backend `.env` or secret manager. Set request timeouts (5s) and fallback responses. |
| **Model Asset Distribution** (Static CDN / GitHub Releases) | Static file hosting delivering `.onnx` model weights and MediaPipe `.wasm` assets to frontend. | Enable HTTP Range requests, gzip/brotli compression, and Cache-Control headers (`max-age=31536000, immutable`) for fast browser startup. |
| **Web Speech API** (Browser Built-in) | `window.speechSynthesis` invocation on the client. | Optional accessibility feature: speaks the translated English sentence aloud locally with zero latency or external service dependency. |

### Internal Boundaries

| Boundary | Communication Method | Considerations |
|----------|----------------------|----------------|
| **Main UI Thread ↔ Web Worker** | `Worker.postMessage()` using `Transferable` (`[ImageBitmap]`). | Keeps UI thread at 60 FPS. Implement frame dropping if worker message queue is busy. |
| **MediaPipe JS ↔ Normalizer Engine** | In-memory JavaScript object/array transform. | Pure functional transformation; converts 21 landmark objects into a single contiguous `Float32Array`. |
| **Normalizer Engine ↔ ONNX Runtime Web** | `new ort.Tensor('float32', floatArray, shape)`. | Avoid memory reallocations by reusing input tensor buffers where possible. |
| **Classifier ↔ Sequence Decoder FSM** | Direct synchronous method call (`decoder.processFrame(label, conf)`). | Deterministic state machine; emits committed characters or null without async delay. |
| **Sequence Decoder ↔ React UI Buffer** | React state updater / Zustand store dispatch. | Updates active word display and candidate confidence indicators on the screen. |
| **Frontend UI ↔ FastAPI Backend** | Asynchronous HTTP `fetch` / `axios` call (`POST /api/v1/interpret`). | Triggered only on explicit user review / submit. Gracefully displays loading spinners and network error toasts. |

---

## Sources

- **MediaPipe Tasks Vision Documentation:** Google Edge AI Solutions for Web (`@mediapipe/tasks-vision` HandLandmarker).
- **ONNX Runtime Web Documentation:** Microsoft ONNX Runtime Web (WASM and CPU execution providers, multi-threading).
- **WLASL Dataset Paper:** *Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison* (Li et al., WACV 2020).
- **ASL Citizen Dataset Paper:** *ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition* (Desai et al., Microsoft Research, 2023).
- **MDN Web Docs:** *Using Web Workers, Transferable Objects, and OffscreenCanvas for High-Performance Video Processing*.
- **Project Specifications:** `PROJECT.md` and `project.md` (Architectural constraints, CPU deployment target, and intermediate JSON contracts).

---
*Architecture research for: Real-Time ASL Interpreter*
*Researched: 2026-11-24*
