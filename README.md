# ASL Interpreter

A real-time American Sign Language (ASL) fingerspelling and isolated vocabulary recognition system built for an academic BTech CSE / AI-ML project. It runs hand landmark extraction and neural-network inference **entirely in the browser on CPU (WebAssembly)** and pairs a stateful sequence decoder with an optional, guardrailed FastAPI backend that converts recognized ASL gloss/letter tokens into readable English.

---

## 1. What This Project Is For

- **Accessible, Privacy-Preserving ASL Recognition:** Raw webcam video never leaves the user's device. Hand landmarks and ONNX model inference run locally in the browser, and only structured recognition tokens (`IntermediateRecord`) are sent to the backend when LLM interpretation is requested.
- **Reproducible End-to-End ML Pipeline:** Connects dataset curation, signer-independent splitting, canonical 3D landmark normalization, PyTorch training, ONNX export with numerical parity verification, browser WASM inference, and quantitative evaluation.
- **Strict Security & Linguistic Boundaries:** LLM API keys remain strictly server-side behind FastAPI (`backend/`), and the system respects ASL grammar and fingerspelling conventions rather than treating ASL as word-for-word signed English.

---

## 2. What This Project Does

### End-to-End Pipeline

1. **On-Device Hand Landmark Extraction (Browser)**
   - Uses `@mediapipe/tasks-vision` (`hand_landmarker.task`) in a Web Worker to extract 21 3D landmarks per hand (up to 2 hands) from the live webcam stream.
2. **Canonical Feature Normalization & Trajectory Encoding**
   - Normalizes each frame into a **128-float canonical hand tensor** (`src/asl/features/normalization.py` and `frontend/src/features/normalization.ts`): Left hand in Slot 0 (`0..63`), Right hand in Slot 1 (`64..127`), wrist-centered ($P_i - P_0$) and scaled by rigid palm length $d_{\text{palm}} = \max(\|P_9 - P_0\|, 10^{-6})$.
   - Builds **140-float trajectory tensors** (`asl/features/trajectory.py`) by appending 12 palm-scaled wrist velocity and window-centered position features for motion models.
3. **Multi-Model CPU Inference (`onnxruntime-web` WASM)**
   - **`alphabet_mlp.onnx` (25 classes):** Static fingerspelling classifier for `A–I`, `K–Y`, and `nothing`.
   - **`dynamic_jz.onnx` (3 classes):** 24-frame (`T=24`) sequence classifier for dynamic motion letters `J`, `Z`, and `Non-Dynamic` (with hard-negative rejection for static holds and lateral bounces).
   - **`wlasl100_classifier.onnx` (100 classes):** 32-frame (`T=32`) isolated ASL word gloss classifier trained on WLASL100 with Maximum Softmax Probability (MSP) and Shannon entropy out-of-distribution (OOD) gating (`frontend/src/features/vocabGating.ts`).
4. **Stateful Sequence Decoding & Token Stream**
   - `SequenceDecoder` (`frontend/src/features/sequenceDecoder.ts`) applies rolling-window voting, hold-duration thresholds, and refractory cooldowns to prevent duplicate frame-level character emission, alongside a push-to-sign workflow for isolated vocabulary signs.
5. **Guardrailed LLM Interpretation (`backend/`)**
   - FastAPI (`backend/main.py`) validates incoming `IntermediateRecord` payloads with Pydantic v2, enforces per-IP sliding-window rate limiting, and proxies requests via async `httpx` (`backend/llm_client.py`) to an OpenAI-compatible chat completions endpoint (configured for Groq `openai/gpt-oss-120b`, or deterministic `LLM_MOCK_MODE=true` for offline testing).

### Repository Layout

- `src/asl/` — Shared Python feature normalization, trajectory math, and PyTorch model definitions
- `scripts/` — Data preparation (`data/`), training (`train/`), ONNX export (`export/`), evaluation (`eval/`), and dataset auditing (`tools/`)
- `frontend/` — React + TypeScript + Vite web application, Web Worker inference, and Vitest suites
- `backend/` — FastAPI LLM interpretation proxy, Pydantic schemas, prompts, and rate limiter
- `tests/` — Pytest suites for normalization/trajectory parity, ONNX export, models, datasets, and backend API
- `reports/` — Generated evaluation metrics (`eval_metrics.json`), confusion matrices (`figures/`), and `EVALUATION_REPORT.md`
- `DATASET_CARD.md` — Dataset provenance, licensing, split methodology, and academic honesty caveats

---

## 3. Requirements & How to Use

### Prerequisites

- **Python:** `>= 3.12` (evaluated on Python `3.12.16`)
- **Node.js & npm:** Node.js LTS (`v20.x` or `v22.x`)
- **Browser:** Modern Chromium/Firefox/Edge with WebAssembly support and a webcam (for live signing)

### Setup

1. **Create and activate the Python virtual environment, then install dependencies:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[ml,dev]"
   ```

2. **Install frontend dependencies:**

   ```bash
   npm install
   ```

3. **Configure backend environment variables:**

   Copy `backend/.env.example` to `backend/.env` and set your server-side LLM credentials:

   ```dotenv
   LLM_API_BASE=https://api.groq.com/openai/v1
   LLM_API_KEY=your_api_key_here
   LLM_MODEL=openai/gpt-oss-120b
   LLM_MOCK_MODE=false
   LLM_TEMPERATURE=0.2
   ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
   RATE_LIMIT_REQUESTS=20
   RATE_LIMIT_WINDOW_SECONDS=60
   ```

   > Set `LLM_MOCK_MODE=true` to test the full UI and backend pipeline without external API calls.

### Running the Application

Start the FastAPI backend and Vite frontend in separate terminals (Vite proxies `/api` to `http://127.0.0.1:8000`):

```bash
# Terminal 1: Backend
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Frontend
npm --prefix frontend run dev
```

Open `http://localhost:5173` in your browser, allow webcam access, and use the live view for fingerspelling, push-to-sign isolated vocabulary, and English interpretation.

### Running Tests & Evaluation

```bash
# Python unit, ONNX export, and backend API tests
.venv/bin/pytest

# Frontend Vitest suite
npm test

# Python <-> TypeScript normalization parity check
npm run test:parity

# Full benchmark & evaluation report generation (writes reports/EVALUATION_REPORT.md)
.venv/bin/python -m scripts.eval.evaluate_all
```

---

## 4. Benchmarks, Accuracy & Evaluations

All metrics below are reproduced from [`reports/EVALUATION_REPORT.md`](reports/EVALUATION_REPORT.md) (generated `2026-12-11T16:32:04Z`) using raw CV/decoder outputs without LLM post-correction.

### 4.1 Model Accuracy & PyTorch–ONNX Parity

| Model | Test Samples | Classes | Macro-Precision | Macro-Recall | Macro-F1 | Accuracy | Max Logit Diff | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `alphabet_mlp` | 4,500 | 25 | 0.9659 | 0.9651 | 0.9652 | 0.9651 | `1.91e-05` | `1.0000` |
| `dynamic_jz` | 2,024 | 3 | 0.9939 | 0.9942 | 0.9940 | 0.9941 | `3.81e-06` | `1.0000` |
| `wlasl100_classifier` | 156 | 100 | 0.4198 | 0.4187 | 0.3666 | 0.4295 | `4.77e-06` | `1.0000` |

### 4.2 Classical ML Baselines vs. `AlphabetMLP`

| Model / Estimator | Macro-Precision | Macro-Recall | Macro-F1 | Accuracy | Fit Time (s) | Predict Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `LinearSVC (C=1.0)` | 0.9272 | 0.9249 | 0.9252 | 0.9249 | 4.56 | 0.0057 |
| `RandomForestClassifier` (100 trees) | 0.9595 | 0.9589 | 0.9589 | 0.9589 | 10.97 | 0.0525 |
| **`AlphabetMLP` (ONNX CPU)** | **0.9659** | **0.9651** | **0.9652** | **0.9651** | — | — |

### 4.3 Sequence Decoding & OOD-Gated WER Benchmarks

- **Fingerspelling (`SequenceDecoder('balanced')`, 50-word benchmark, 268 reference characters):**
  - Aggregate Character Error Rate (CER): **`0.00%`** (`0` character edits)
  - Exact Word Match Rate: **`100.00%`** (`50 / 50`)

- **WLASL100 Isolated Vocabulary (156 ID test clips, 60 OOD validation clips):**

| Operating Point | Top-1 Acc | Top-5 Acc | Closed-Set / Gated ID WER | ID Acceptance | OOD Rejection |
|---|---:|---:|---:|---:|---:|
| Closed-Set (No Gating) | 0.4295 | 0.7500 | 0.5705 | 1.0000 | 0.0000 |
| OOD-Gated (`calibrated`, `conf>=0.35`, `ent<=0.65`) | — | — | 0.4722 | 0.6923 | 0.5167 |
| OOD-Gated (`production_default`, `conf>=0.55`, `ent<=0.55`) | — | — | 0.3968 | 0.4038 | 0.5500 |

### 4.4 Single-Thread CPU & Browser-Equivalent WASM Latency

Measured on `AMD Ryzen 7 5800H with Radeon Graphics` (`16 cores`, `15.46 GB RAM`), `Python 3.12.16`, `onnxruntime 1.32.0`, `torch 2.15.0+cu132`, single-threaded (`1T` / WASM `1T SIMD`):

| Runtime | Model | Artifact Size (KB) | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | FPS Equiv |
|---|---|---:|---:|---:|---:|---:|---:|
| Python ORT CPU (1T) | `alphabet_mlp` | 270.9 | 0.020 | 0.029 | 0.032 | 0.022 | 45,810.3 |
| Python ORT CPU (1T) | `dynamic_jz` | 135.7 | 0.056 | 0.074 | 0.090 | 0.059 | 16,858.9 |
| Python ORT CPU (1T) | `wlasl100_classifier` | 2,188.1 | 0.667 | 0.686 | 0.695 | 0.669 | 1,495.1 |
| Node `onnxruntime-web` WASM (1T SIMD) | `alphabet_mlp` | 270.9 | 0.073 | 0.144 | 0.255 | 0.086 | 11,640.7 |
| Node `onnxruntime-web` WASM (1T SIMD) | `dynamic_jz` | 135.7 | 0.154 | 0.263 | 0.637 | 0.179 | 5,572.3 |
| Node `onnxruntime-web` WASM (1T SIMD) | `wlasl100_classifier` | 2,188.1 | 1.334 | 1.626 | 1.720 | 1.364 | 733.3 |

Python feature preprocessing overhead: `normalize_frame` (`0.0281 ms` p50), `build_trajectory_tensor` (`0.0136 ms` p50), `resample_clip_to_fixed_length` (`0.0158 ms` p50).

### 4.5 Dataset Provenance & Academic Honesty Summary

| Dataset | Train | Val | Test | OOD Val | Split & Leakage Audit |
|---|---:|---:|---:|---:|---|
| Kaggle ASL Alphabet (25 static classes) | 21,000 | 4,500 | 4,500 | — | 70/15/15 source-image split **before** mirroring (`0` filepath overlaps; upstream lacks signer IDs) |
| Phase 3 Dynamic J/Z (3 classes) | 9,436 | 2,021 | 2,024 | — | Partition-isolated synthetic strokes + `(signer_id, take_id)` group-split recorded clips |
| WLASL100 (100 glosses, 64 signers) | 1,116 (44 signers) | 299 (10 signers) | 156 (10 signers) | 60 | Strict signer-independent `GroupShuffleSplit` (`0` signer-ID overlaps) |

For full dataset citations, licensing, and methodological caveats, see [`DATASET_CARD.md`](DATASET_CARD.md) and [`reports/EVALUATION_REPORT.md`](reports/EVALUATION_REPORT.md).
