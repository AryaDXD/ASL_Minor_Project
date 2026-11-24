# Stack Research

**Domain:** Real-Time American Sign Language (ASL) Recognition & English Interpretation with Browser CPU Deployment  
**Researched:** 2026-11-24  
**Confidence:** HIGH (Synthesized from official MediaPipe Tasks Vision specifications, ONNX Runtime Web WASM documentation, PyTorch ONNX export standards, and browser-first machine learning benchmarks)

---

## Executive Stack Summary

Building an honest, real-time American Sign Language (ASL) recognition system capable of running in standard web browsers on consumer CPU hardware requires a disciplined separation of concerns across three distinct runtimes:

1. **Development & Training Runtime (Python 3.11, PyTorch 2.5/2.6, CUDA 12, MediaPipe Tasks Python):** High-throughput offline extraction of 21 3D hand landmarks ($x, y, z$) per hand from public datasets (Kaggle ASL Alphabet, WLASL100, ASL Citizen), deterministic landmark normalization, training compact Multi-Layer Perceptrons (MLP for static A–Z letters) and Recurrent Neural Networks (GRU/BiLSTM for dynamic letters J/Z and isolated signs), followed by standard ONNX operator export.
2. **Client-Side Perception & Inference Runtime (React 18.3 / Vite 6 / TypeScript 5.7, MediaPipe Tasks Vision JS, ONNX Runtime Web WASM):** Zero-install, on-device webcam ingestion, local hand landmark extraction, mathematical parity normalization in TypeScript, single-thread or multi-thread WASM CPU model inference, and stateful sequence decoding with voting and debounce filters. Raw camera frames **never leave the user's browser**.
3. **Server-Side Interpretation Runtime (FastAPI, Pydantic v2, Uvicorn, Async HTTPX):** Stateless backend proxy receiving structured recognition JSON payloads (`{mode: "fingerspelling", tokens: [...], confidence: [...]}`) and translating ASL gloss sequences into coherent natural English through constrained LLM prompts without exposing private API credentials or streaming video frames.

---

## Recommended Stack

### Core Technologies

| Technology | Version | Purpose | Why Recommended | Confidence |
|------------|---------|---------|-----------------|------------|
| **Python** | `3.11.x` (or `3.12.x`) | Training, preprocessing, and backend environment | **Python 3.11** is the golden standard for ML stability in late 2024–2026. Precompiled wheels for PyTorch (CUDA 12), MediaPipe C++ bindings, OpenCV, and ONNX are rock solid. Python 3.14 is currently too new for binary wheel support in major ML packages. | HIGH |
| **PyTorch** | `2.5.x` / `2.6.x` | Model design, GPU training, and ONNX export | Industry standard for research and reproducible neural network modeling. Provides mature `torch.onnx.export` with native support for dynamic sequence axes, constant folding, and clean mapping of linear layers, GRUs, and LSTMs to ONNX Opset 17. | HIGH |
| **MediaPipe Tasks Vision (Python)** | `mediapipe >= 0.10.14` | Offline landmark extraction on training datasets | Official Google AI Edge suite. Extracts 21 3D landmarks per hand with handedness and visibility scores using the unified `hand_landmarker.task` model bundle, matching the client-side JavaScript detector. | HIGH |
| **MediaPipe Tasks Vision (Web JS)** | `@mediapipe/tasks-vision ^0.10.14` (or `^1.2.3`) | Browser-side real-time hand landmark extraction | Extracts landmarks on-device using WebAssembly and WebGL/CPU delegates in the browser without server roundtrips. Uses identical `hand_landmarker.task` weights as Python, enabling exact feature parity. | HIGH |
| **ONNX Runtime Web** | `onnxruntime-web ^1.20.0` (or `^1.31.0`) | Client-side CPU neural network inference | High-performance inference engine for web browsers. Compiles models to WebAssembly (WASM) with SIMD optimization and optional multi-threading. Enables sub-10ms CPU inference for compact MLPs and GRUs without requiring WebGPU or discrete GPUs. | HIGH |
| **ONNX (Python)** | `onnx >= 1.17.0` | Model serialization, verification, and graph checking | Validates exported PyTorch computational graphs (`onnx.checker.check_model`), checks operator support for WASM runtimes, and inspects node shapes and types before web deployment. | HIGH |
| **TypeScript** | `^5.7.0` | Type-safe client development and parity normalization | Enforces strict compile-time types for landmark coordinates, normalization tensors, sequence decoder states, and intermediate JSON schemas shared with the backend. | HIGH |
| **React** | `^18.3.1` (or `^19.0.0`) | Client user interface and camera/canvas state management | Standard component framework for building responsive accessibility UIs, managing webcam preview lifecycles, debug landmark canvas overlays, and live fingerspelling text buffers. | HIGH |
| **Vite** | `^6.0.0` | Frontend build tool and local development server | Fast ES-module bundler with native support for Web Workers (`new Worker(new URL(...), {type: 'module'}))`), WebAssembly asset loading, and flexible header configuration for cross-origin isolation. | HIGH |
| **FastAPI** | `^0.115.0` | Interpretation backend and API key firewall | Modern, high-performance async Python web framework. Validates intermediate JSON recognition payloads via Pydantic v2 schemas and proxies requests to LLM APIs, keeping private credentials strictly server-side. | HIGH |
| **Pydantic** | `^2.10.0` | Request/response data validation and serialization | Rust-backed schema validation guaranteeing that client-submitted recognition records conform strictly to the expected token and confidence schema before reaching prompt constructors. | HIGH |

---

### Supporting Libraries

| Library | Version | Purpose | When to Use | Confidence |
|---------|---------|---------|-------------|------------|
| **OpenCV Python** (`opencv-python`) | `^4.10.0` | Frame reading, color conversion (BGR to RGB), video decoding | Used in offline dataset processing scripts (`extract_landmarks.py`) to decode video files (WLASL) and image files (Kaggle ASL Alphabet) into numpy arrays for MediaPipe. | HIGH |
| **NumPy** | `^1.26.4` (or `^2.1.0`) | High-performance array manipulation and tensor math | Primary data structure for landmark coordinate math, translation centering (relative to wrist), anatomical scale normalization, and synthetic augmentation. | HIGH |
| **Pandas** | `^2.2.0` | Dataset metadata auditing and split management | Ingests WLASL JSON index files, maps class glosses to integer IDs, audits missing video URLs, and partitions samples by signer ID to prevent data leakage. | HIGH |
| **scikit-learn** | `^1.5.0` / `^1.6.0` | Baseline ML models and evaluation metrics | Generates classical baselines (Linear SVM, Random Forest) on landmark features; computes multi-class Macro-F1, per-class confusion matrices, and `GroupKFold` signer splits. | HIGH |
| **Uvicorn** | `^0.34.0` | ASGI web server for FastAPI | Production-grade server running the FastAPI backend with async event loop handling concurrent translation requests. | HIGH |
| **HTTPX** | `^0.28.0` | Asynchronous HTTP client for backend LLM calls | Dispatches non-blocking async requests from FastAPI to external LLM providers (OpenAI, Anthropic, or local Ollama) with connection pooling and timeouts. | HIGH |
| **python-dotenv** | `^1.0.1` | Environment variable loader | Loads server-side `.env` files containing LLM provider API keys and configuration flags without hardcoding secrets in source control. | HIGH |
| **Lucide React** (`lucide-react`) | `^0.460.0` | Accessible UI iconography | Visual controls for camera toggle, flip/mirror view, landmark skeleton overlay toggle, buffer backspace, clear, undo, and audio playback. | HIGH |
| **Tailwind CSS** | `^3.4.0` (or `^4.0.0`) | Utility-first CSS styling | Rapid styling for responsive split-screen layouts (camera feed on left, recognition buffer and AI interpretation on right) with high-contrast accessibility color palettes. | HIGH |
| **vite-plugin-static-copy** | `^2.2.0` | Vite build asset management | Copies ONNX Runtime Web WebAssembly binaries (`ort-wasm*.wasm`) and MediaPipe `.wasm` assets from `node_modules` into the build distribution folder (`dist/`). | HIGH |
| **Vitest** | `^2.1.0` | Client-side unit and parity testing | Executes mathematical parity test suites in JavaScript/TypeScript, validating that browser normalization outputs match Python reference fixtures within $10^{-5}$ precision. | HIGH |
| **Pytest** (`pytest`, `pytest-asyncio`) | `^8.3.0` | Python test runner | Runs automated tests for feature normalization, ONNX export verification, model inference consistency, and FastAPI interpretation endpoint contract validation. | HIGH |
| **tqdm** | `^4.67.0` | Terminal progress monitoring | Displays ETA and processing rates during bulk video frame decoding and offline landmark extraction across thousands of WLASL clips. | HIGH |

---

### Development & Operational Tools

| Tool | Purpose | Configuration / Integration Notes | Confidence |
|------|---------|-----------------------------------|------------|
| **Python `venv` / `uv`** | Isolated Python virtual environment | Creates clean Python 3.11 environment (`python3.11 -m venv .venv`). `uv` can be used as an ultra-fast drop-in alternative for instant dependency resolution. | HIGH |
| **Ruff** (`ruff`) | Fast Python linter and code formatter | Enforces PEP 8, import sorting, and code cleanliness across the `asl/` and `backend/` codebases, replacing flake8, black, and isort in a single binary. | HIGH |
| **Node.js LTS** (`v20.x` or `v22.x`) | JavaScript / TypeScript runtime | Standard developer environment for installing npm packages, running the Vite development server, and executing Vitest suites. | HIGH |
| **Git LFS** / Local Data Store | Handling model weights and test vectors | Large video archives (WLASL) and raw image sets (Kaggle) are strictly excluded via `.gitignore`. Model checkpoints (`.onnx`, `.pth`) are versioned through Git LFS or hosted via GitHub Releases. | HIGH |

---

## Installation & Setup

### 1. Python Machine Learning & Training Environment

```bash
# Ensure Python 3.11 is used
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1/12.4 support (adjust compute platform per local GPU)
# For Linux with NVIDIA GPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# For CPU-only development machine:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install Computer Vision, MediaPipe, and ML core
pip install mediapipe opencv-python onnx onnxruntime
pip install numpy pandas scikit-learn matplotlib tqdm jupyter

# Install Testing & Linting tools
pip install pytest pytest-asyncio ruff
```

### 2. Python Backend (FastAPI Translation Service)

```bash
cd backend
source ../.venv/bin/activate

# Install backend dependencies
pip install fastapi uvicorn[standard] pydantic httpx python-dotenv pytest
```

### 3. Frontend Web Application (React + TypeScript + Vite)

```bash
cd frontend

# Install core client libraries
npm install react react-dom
npm install @mediapipe/tasks-vision onnxruntime-web

# Install UI styling & iconography
npm install -D tailwindcss postcss autoprefixer
npm install lucide-react

# Install Vite, TypeScript, Testing, and Asset Copy plugins
npm install -D vite @vitejs/plugin-react typescript @types/react @types/react-dom
npm install -D vite-plugin-static-copy vitest @testing-library/react @testing-library/jest-dom jsdom
```

---

## Alternatives Considered & Trade-Off Analysis

| Recommended Technology | Alternative Option | When the Alternative Would Make Sense | Why Recommended Choice is Better for ASL Interpreter |
|------------------------|--------------------|---------------------------------------|-------------------------------------------------------|
| **ONNX Runtime Web (WASM)** | **TensorFlow.js (TFJS)** | If the entire training stack were built in TensorFlow/Keras and deployed strictly using TFJS layers. | ONNX Runtime Web has significantly smaller runtime memory overhead, superior WebAssembly SIMD execution speed on CPUs, and avoids the fragile two-step conversion pipeline (`PyTorch -> ONNX -> TF -> TFJS`). PyTorch exports directly to ONNX via `torch.onnx.export`. |
| **MediaPipe Tasks Vision (Web JS)** | **Custom Browser YOLO / MobileNet Hand Keypoint Model** | If custom keypoints outside the 21 standard hand landmarks were required (e.g., forearm musculature or custom wrist sensors). | MediaPipe Hand Landmarker is extensively pre-trained on millions of diverse hands, handles varied skin tones and challenging angles, and runs at 30–60 FPS on standard CPUs using Google’s optimized C++/WASM binaries. Training a custom hand detector from scratch would consume months of engineering without matching robustness. |
| **React + Vite (SPA)** | **Next.js (App Router / SSR)** | If the project were primarily an e-commerce or content portal requiring Server-Side Rendering (SSR) and search engine optimization (SEO). | MediaPipe and ONNX Runtime Web rely exclusively on client-side browser APIs (`navigator.mediaDevices`, `WebAssembly`, `HTMLVideoElement`, `OffscreenCanvas`). Next.js SSR creates hydration headaches and server-side execution crashes when importing WASM modules. A pure client-side SPA with Vite is simpler, faster to bundle, and avoids SSR conflicts. |
| **Compact MLP & GRU on 3D Landmarks** | **Raw Video 3D CNNs (I3D, SlowFast, VideoMAE)** | If building an offline batch-processing supercomputer system with multi-GPU cloud clusters where latency and compute budgets are unlimited. | 3D CNNs require high-end GPUs, processing gigabytes of raw pixel data, and take 200–500ms per window. They cannot run in real-time in a web browser on CPU. Landmark-based MLPs (for static letters) and GRUs (for sequences) require less than 1 MB of memory, execute in under 5ms on CPU, and preserve complete user privacy. |
| **FastAPI + Async HTTPX** | **Node.js Express / Next.js API Routes** | If the entire backend team only knew JavaScript/TypeScript and no Python ML code existed. | Python is already the core language of the project for dataset curation and PyTorch training. FastAPI provides native Pydantic v2 validation matching the Python training schemas, allows sharing data-card verification scripts, and handles asynchronous outbound LLM calls with minimal overhead. |
| **Generic HTTPX LLM Proxy** | **Proprietary SDKs (`openai`, `anthropic`, `google-genai`)** | If tightly coupling the application to a single vendor's proprietary features (like OpenAI Assistants or Anthropic computer use). | ASL interpretation requires vendor flexibility. Using async HTTPX with standard JSON requests allows switching between OpenAI, Anthropic, Google Gemini, or a locally hosted Ollama/vLLM instance with a single environment variable change (`LLM_API_BASE`). |

---

## What NOT to Use (and Why)

| Avoided Technology / Pattern | Technical & Domain Hazards | Prescribed Alternative |
|------------------------------|----------------------------|------------------------|
| **Legacy `@mediapipe/hands` and `@mediapipe/camera_utils`** | Deprecated by Google in 2023. These legacy packages rely on global CDN script injections, break modern ES-module bundling in Vite, have unmaintained npm dependencies, and do not share the unified `.task` format used in modern Python MediaPipe. | Use **`@mediapipe/tasks-vision`** using `FilesetResolver.forVisionTasks` and `HandLandmarker.createFromOptions`. |
| **Streaming Live Webcam Frames to External Cloud/LLM** | Violates fundamental privacy expectations: signers' living spaces, faces, and personal environments are broadcast to remote servers. Additionally, network latency (200–800ms) and bandwidth costs make real-time 30 FPS visual feedback impossible. | **Local client-side perception**: run MediaPipe and ONNX in the browser; only transmit finalized, structured recognition tokens (`INT-01`) to the backend. |
| **Client-Side LLM API Invocations (Calling OpenAI/Claude from Browser)** | Puts secret API keys directly into client JavaScript where any user can inspect them via DevTools Network tab. Causes CORS errors and invites credential theft and unauthorized billing. | Proxy all translation requests through the **FastAPI backend** (`/api/v1/interpret`), keeping credentials secure in environment variables. |
| **Python 3.14 for Machine Learning Development** | Python 3.14 was recently released and lacks precompiled binary wheels for PyTorch CUDA, MediaPipe C++ bindings, and ONNX Runtime. Forcing installation triggers complex compilation from source that frequently fails on C++ dependencies. | Use **Python 3.11** (or verified 3.12) in dedicated virtual environments. |
| **Heavy 3D Video CNNs (I3D, SlowFast, VideoMAE)** | Requires gigabytes of VRAM and tens of billions of FLOPs per second. Impossible to execute on client laptop CPUs at interactive frame rates (30 FPS). | **Hand landmark representation** fed to compact MLPs (128–256 hidden units) and GRUs (64–128 units), executing in $< 5\text{ms}$ on WASM CPU. |
| **Random Train/Test Splitting (`train_test_split(shuffle=True)`) on Video/Signer Data** | Critical methodological error causing massive data leakage. Adjacent frames or the same signers appear in both train and test partitions, yielding false $>98\%$ training accuracy that collapses to $<25\%$ on unseen signers. | Use **Signer-Independent (SI)** splits partitioned strictly by Signer ID using `GroupKFold` or benchmark-defined split metadata (WLASL / ASL Citizen). |
| **Direct Frame-Level Character Emission (No Buffer/Debounce)** | Emitting predictions directly to the output text field on every frame produces 30 identical characters per second when holding a pose (e.g., `AAAAA...`), rendering word construction unusable. | Implement a **Stateful Sequence Decoder** with rolling window voting ($\ge 65\text{--}70\%$), stable hold duration thresholds ($300\text{--}400\text{ms}$), and refractory cooldown timers. |
| **Unconstrained Autoregressive Translation Prompts** | Asking an LLM to "translate this ASL" without strict constraints causes severe hallucinations: the model invents people, objects, and narrative context not present in the signed glosses. | Use **constrained, few-shot system prompts** with low temperature ($\le 0.2$), explicit ambiguity flags, and visible separation between raw glosses and the English interpretation. |

---

## Stack Patterns by Variant

### Variant 1: Low-End Consumer Laptop / Resource-Constrained CPU
- **Problem:** Client CPU cannot sustain 30 FPS simultaneous MediaPipe landmark extraction and ONNX model evaluation on the main thread, causing UI stutter and frame queue latency.
- **Architecture Pattern:**
  1. Offload perception to a dedicated **Web Worker** using `OffscreenCanvas` and `ImageBitmap` zero-copy transfers.
  2. Implement **Dynamic Frame Throttling**: decouple camera capture (30 FPS) from model inference (process 1 out of every 2 or 3 frames, giving 10–15 FPS inference), which is more than adequate for fingerspelling gestures.
  3. Set `ort.env.wasm.numThreads = 1` to eliminate Web Worker thread pool contention on dual-core CPUs.

### Variant 2: Modern Desktop Browser with WebGPU Support
- **Problem:** Client has modern hardware and wishes to leverage local GPU acceleration for lower latency.
- **Architecture Pattern:**
  1. Initialize ONNX Runtime Web with progressive fallback:
     ```typescript
     const session = await ort.InferenceSession.create(modelUrl, {
       executionProviders: ['webgpu', 'wasm']
     });
     ```
  2. If the user's browser supports WebGPU, inference executes with sub-millisecond latency; if WebGPU initialization fails or is disabled, the session falls back transparently to WASM CPU without breaking the UI.

### Variant 3: Air-Gapped / Offline Local Deployment
- **Problem:** Deployment environment has restricted or intermittent internet connectivity and cannot fetch WASM binaries or `.task` models from CDNs (`cdn.jsdelivr.net` or Google Cloud Storage).
- **Architecture Pattern:**
  1. Use `vite-plugin-static-copy` to vendor all required assets locally inside the Vite project `public/` directory:
     - `public/wasm/ort-wasm-simd-threaded.wasm`
     - `public/wasm/vision_wasm_internal.wasm`
     - `public/models/hand_landmarker.task`
     - `public/models/asl_alphabet_mlp.onnx`
     - `public/models/asl_signs_gru.onnx`
  2. Configure local asset paths:
     ```typescript
     ort.env.wasm.wasmPaths = `${window.location.origin}/wasm/`;
     const vision = await FilesetResolver.forVisionTasks(`${window.location.origin}/wasm/`);
     ```

### Variant 4: Advanced Continuous Sign Language Extension (Post-Milestone)
- **Problem:** Expanding from isolated word signs (WLASL100) to continuous conversational ASL sentences requiring body context and non-manual signals.
- **Architecture Pattern:**
  1. Upgrade perception from `HandLandmarker` to **`PoseLandmarker`** + **`FaceLandmarker`** (or MediaPipe Holistic) to capture body-relative hand positions and facial grammar.
  2. Replace fixed-window GRU with a **Connectionist Temporal Classification (CTC)** temporal encoder or lightweight causal Transformer to handle continuous sign spotting without explicit sign-boundary triggers.

---

## Version Compatibility Matrix

| Package A | Compatible With | Verification & Integration Notes |
|-----------|-----------------|----------------------------------|
| **Python 3.11.x** | `torch == 2.5.*` / `2.6.*`<br>`mediapipe == 0.10.*`<br>`onnx == 1.17.*` | Perfectly stable precompiled manylinux wheels. Avoids building C++ extensions from source. |
| **PyTorch 2.5 / 2.6** | `ONNX Opset 17` | Use `opset_version=17` in `torch.onnx.export`. Opset 17 natively handles dynamic shapes, constant folding, and recurrent operators (`nn.GRU`, `nn.LSTM`) without deprecated tensor layout bugs. |
| **`onnxruntime-web` (1.20+)** | **Vite 6.x** | Requires serving `.wasm` binaries with `application/wasm` MIME type. WASM files must be statically copied to `public/` or referenced from an exact-matching CDN version. |
| **`@mediapipe/tasks-vision` (0.10.14+)** | **Browser MediaDevices API** | Operates on standard HTML `<video>` elements or `ImageBitmap` streams in Web Workers. Requires WebAssembly support in browser. |
| **React 18.3 / 19.0** | **`onnxruntime-web`** | Initialize `InferenceSession` inside an isolated singleton service or persistent `useEffect` to prevent duplicate model instantiation during React StrictMode mount cycles. |
| **FastAPI 0.115+** | **Pydantic 2.10+** | Native Rust-backed Pydantic v2 core delivers high-speed validation for nested recognition JSON payloads without legacy Pydantic v1 deprecation warnings. |

---

## Sources & Verification

- **Google MediaPipe Tasks Vision Web Documentation:** Verified `HandLandmarker`, `FilesetResolver.forVisionTasks`, and `.task` bundle APIs ([ai.google.dev](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js)) — *Confidence: HIGH*
- **ONNX Runtime Web JavaScript API & WASM Documentation:** Verified `ort.env.wasm.wasmPaths`, WebAssembly SIMD execution, and multi-threading requirements ([onnxruntime.ai](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)) — *Confidence: HIGH*
- **PyTorch ONNX Export Documentation:** Verified dynamic axes syntax, recurrent network export parameters (`nn.GRU`, `nn.LSTM`), and opset 17 compatibility ([pytorch.org/docs/stable/onnx.html](https://pytorch.org/docs/stable/onnx.html)) — *Confidence: HIGH*
- **FastAPI & Pydantic v2 Release Specifications:** Verified async request handlers, schema generation, and HTTPX proxy patterns ([fastapi.tiangolo.com](https://fastapi.tiangolo.com/)) — *Confidence: HIGH*
- **WLASL & ASL Citizen Benchmark Papers:** Verified dataset structures, 21-keypoint hand coordinate systems, and Signer-Independent evaluation methodologies — *Confidence: HIGH*

---
*Stack research for: Real-Time ASL Recognition & English Interpretation*  
*Researched: 2026-11-24*
