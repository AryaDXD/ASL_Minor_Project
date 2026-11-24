# Project Research Summary

**Project:** ASL Interpreter  
**Domain:** Real-Time American Sign Language (ASL) Recognition & English Interpretation with Browser CPU Deployment  
**Researched:** 2026-11-24  
**Confidence:** HIGH  

---

## Executive Summary

The ASL Interpreter is an academic, privacy-preserving machine learning system designed to recognize American Sign Language (ASL) fingerspelling and isolated vocabulary directly in the web browser on consumer CPU hardware, translating recognized glosses into natural English via a secure language model proxy. Unlike naive prototypes that attempt to stream continuous video to cloud LLMs or use bulky hardware sensor gloves, experts build robust sign recognition through a strict separation of concerns: on-device computer vision perception using Google MediaPipe Hand Landmarker, compact neural network inference via ONNX Runtime Web (WASM SIMD), stateful sequence decoding, and a constrained, server-side gloss-to-English translation proxy.

The recommended architectural approach decouples development and production into three disciplined layers. First, an offline PyTorch environment processes landmark datasets (Kaggle ASL Alphabet, WLASL100, ASL Citizen) with strict Signer-Independent (SI) validation splits and exports lightweight models (MLPs for static letters, GRUs for dynamic gestures and isolated signs) to ONNX Opset 17. Second, a client-side React/Vite/TypeScript single-page application runs MediaPipe and ONNX models inside dedicated Web Workers using zero-copy `ImageBitmap` transfers, executing deterministic landmark normalization and finite-state-machine (FSM) debouncing entirely on the user's CPU without streaming raw video. Third, an asynchronous FastAPI backend receives structured JSON tokens (`INT-01`) to perform hallucination-suppressed gloss-to-English interpretation while securing third-party LLM credentials.

The primary technical and domain risks center on cross-platform normalization parity, signer data leakage, and temporal decoding instability. If feature normalization differs between Python and JavaScript, model accuracy drops to near zero without runtime errors; this is mitigated by an upfront, cross-language parity rig asserting $<10^{-5}$ float32 tolerance. Signer leakage—training and testing on identical signers—creates illusions of $>98\%$ accuracy that collapse in real-world deployment; this is prevented by strict `GroupKFold` signer partitioning. Finally, frame-by-frame prediction flooding and autoregressive LLM hallucination are eliminated through a temporal majority voting state machine and rigidly constrained, few-shot translation prompts.

---

## Key Findings

### Recommended Stack

The chosen technology stack eliminates heavy cloud GPU dependencies for computer vision and provides zero-install accessibility on standard laptop hardware. Python 3.11 with PyTorch 2.5/2.6 serves as the offline training engine, paired with MediaPipe Tasks Vision (Python) for bulk feature extraction. The client application utilizes React 18.3, Vite 6, and TypeScript 5.7, executing on-device perception via `@mediapipe/tasks-vision` and onnxruntime-web (v1.20+) with multi-threaded WASM SIMD acceleration. The backend uses Python FastAPI with Pydantic v2 schemas and HTTPX for asynchronous proxying to external LLM providers.

**Core technologies:**
- **Python 3.11 & PyTorch 2.5/2.6:** High-throughput offline landmark training, dynamic sequence modeling, and native ONNX Opset 17 operator export.
- **MediaPipe Tasks Vision JS (`@mediapipe/tasks-vision`):** On-device 21 3D hand landmark detection executing client-side in Web Workers at 30 FPS.
- **ONNX Runtime Web (`onnxruntime-web` WASM):** High-performance CPU neural network inference leveraging SIMD and multi-threading for sub-10ms evaluation.
- **TypeScript 5.7 & React 18.3 (Vite 6):** Type-safe client architecture managing camera lifecycles, canvas overlays, and mathematical parity normalization.
- **FastAPI & Pydantic v2:** High-speed async backend validating structured JSON recognition payloads and firewalling LLM API credentials.
- **HTTPX:** Non-blocking async client dispatching constrained translation prompts to LLM providers.

---

### Expected Features

Detailed domain research establishes a strict feature boundary that prioritizes linguistic validity and privacy over unfeasible marketing claims.

**Must have (table stakes):**
- **Webcam Ingestion & Mirrored Feed (CAM-01):** Smooth 30 FPS video capture with user permissions and horizontal mirror view.
- **Client-Side Hand Landmark Extraction (LND-01):** On-device extraction of 21 3D landmarks per hand with toggleable skeleton visualization.
- **Deterministic Landmark Normalization (LND-02):** Wrist translation and rigid palm bone scale normalization matching Python training.
- **Static Alphabet Classifier (ALP-01):** Browser CPU classification of static A–Z letters (excluding J and Z).
- **Stateful Sequence Decoder & Word Buffer (BUF-01):** Sliding-window voting ($\ge 65\%$), duplicate hold suppression, 400ms refractory cooldown, and SPACE/BACKSPACE/CLEAR controls.
- **Isolated Vocabulary Sign Recognition (SGN-01):** Bounded clip recognition for the WLASL100 baseline with explicit "Push-to-Sign" bounding triggers.
- **Structured Intermediate JSON Representation (INT-01):** Strongly typed data schema decoupling computer vision outputs from translation inputs.
- **Client-Side CPU Browser Deployment (DEP-01):** 100% local perception and inference on standard CPUs with zero video data egress.

**Should have (competitive differentiators):**
- **Dedicated Dynamic Letter Pipeline for J and Z (ALP-02):** Spatio-temporal trajectory classification separating static poses from movement strokes.
- **Python/Browser Parity Test Suite (LND-02):** Automated cross-language tests guaranteeing mathematical consistency ($<10^{-5}$ float tolerance).
- **Hallucination-Suppressed LLM Interpretation (LLM-01):** Constrained few-shot prompt translating glosses to English without inventing missing facts.
- **Signer-Independent Generalization Benchmark (EVAL-01):** Scientific evaluation on unseen signers reporting Macro-F1, CER, WER, and latency.
- **Web Worker Background Inference Threading:** Complete offloading of MediaPipe and ONNX WASM to background threads to guarantee a 60 FPS UI.
- **Dual-Channel Audio/Visual Bridge:** Spoken English synthesis via browser Web Speech API paired with side-by-side gloss and text displays.

**Defer (v2+ / Anti-Features):**
- **Unrestricted Continuous ASL Translation:** Linguistically unfeasible without non-manual facial markers, body pose, and massive continuous parallel corpora.
- **Raw Video Streaming to Cloud/LLMs:** Fatal privacy violation, excessive network latency, and high operational costs.
- **Direct End-to-End Black-Box Video-to-Text:** Prevents user error inspection, auditing, and manual token correction.
- **Wearable Sensor Gloves & 3D Avatars:** Condemned by the Deaf community as paternalistic "disability dongles" and uncanny graphics distractors.
- **Unbounded Vocabulary Recognition:** Leads to extreme class confusion and out-of-vocabulary misclassifications.

---

### Architecture Approach

The system employs a three-tier decoupled architecture:
1. **Perception & Inference Engine (Client Web Worker):** Consumes zero-copy `ImageBitmap` frames from the camera, runs MediaPipe HandLandmarker WASM, normalizes landmark coordinates into 65-dimensional tensors, and evaluates ONNX models on CPU via ONNX Runtime Web.
2. **Stateful Sequence Decoder & Interaction UI (Client Main Thread):** A 4-state Finite State Machine (IDLE, CANDIDATE, EMIT, LOCKED) dampens frame jitter, votes across a rolling window, prevents duplicate characters, and renders real-time candidate confidence and editing controls.
3. **Semantic Interpretation Service (FastAPI Backend):** An isolated, stateless Python microservice that receives verified structured JSON records (`InterpretationRequest`), applies rate limiting, and queries external LLMs using a constrained few-shot system prompt with temperature $\le 0.2$.

```
Webcam ──▶ Web Worker (MediaPipe + ONNX WASM) ──▶ FSM Sequence Decoder ──▶ Intermediate JSON ──▶ FastAPI LLM Proxy ──▶ English UI / TTS
```

**Major components:**
1. **Webcam & Perception Worker:** Ingests video, extracts 21 3D landmarks, and drops stale frames under backpressure.
2. **Deterministic Normalization Engine:** Shifts coordinates to wrist origin and scales by rigid wrist-to-middle-MCP distance.
3. **ONNX Runtime Web Inference Engine:** Executes static MLP and temporal GRU models via WASM SIMD on CPU.
4. **Stateful Sequence Decoder (FSM):** Debounces predictions, enforces stability limits, and manages letter/sign buffers.
5. **FastAPI Interpretation Gateway:** Secures API keys, validates JSON schemas, and enforces anti-hallucination guardrails.

---

### Critical Pitfalls

1. **Signer Leakage & Random Data Splitting:**  
   *Risk:* Randomly splitting multi-signer datasets (WLASL, ASL Citizen) causes models to memorize signer biometric traits rather than signs, yielding $>98\%$ training accuracy that drops to $<25\%$ on live webcam users.  
   *Prevention:* Enforce strict Signer-Independent (SI) splits using `GroupKFold` or benchmark-defined participant splits; validate on an independent test cohort.
2. **Over-Invariance Normalization (Erasing Palm Orientation):**  
   *Risk:* Normalizing landmarks to force the hand upright destroys linguistic palm orientation, making contrastive pairs like **P/K**, **D/G**, **Q/G**, and **U/H** mathematically indistinguishable.  
   *Prevention:* Restrict normalization to translation (wrist at origin) and rigid bone scale; never apply planar rotation alignment to fingerspelling features.
3. **Bounding-Box Min-Max Scale Distortion:**  
   *Risk:* Normalizing by bounding box $[x_{min}, x_{max}]$ distorts hand geometry as fingers curl, making closed fists ('A', 'S', 'E', 'M') artificially inflate.  
   *Prevention:* Normalize scale using rigid anatomical palm bone length (Euclidean distance from Landmark 0 Wrist to Landmark 9 Middle MCP).
4. **Python/Browser Normalization Parity Mismatch:**  
   *Risk:* Divergent coordinate conventions, aspect ratio differences, or array flattening orders between Python OpenCV and browser JavaScript cause models to fail completely in the browser.  
   *Prevention:* Establish an automated cross-language parity rig before model training, testing golden vectors in Python (`pytest`) and TypeScript (`vitest`) to ensure float32 agreement within $10^{-5}$.
5. **Frame Flooding & Epenthetic Transition Noise:**  
   *Risk:* Evaluating predictions on every frame at 30 FPS spams 30 letters/sec on held poses (`AAAAA...`) and captures intermediate physical transitions as false letters.  
   *Prevention:* Implement a stateful sequence decoder with temporal majority voting ($N \ge 6$ frames), refractory cooldowns (300–400ms), and micro-motion double-letter detection.
6. **Autoregressive LLM Hallucinations:**  
   *Risk:* LLMs translate terse gloss sequences (e.g., `[STORE, GO, ME]`) into elaborate fictional narratives, inventing characters, tenses, or inverting negations.  
   *Prevention:* Use constrained system prompts, low temperature ($\le 0.2$), explicit bracketed uncertainty notation, and display raw recognized tokens side-by-side with the translation.

---

## Implications for Roadmap

Based on component dependencies, mathematical prerequisites, and risk mitigations, development must follow a strictly ordered 7-phase structure:

### Phase 1: Foundation, Camera Ingestion & Client-Side Perception Pipeline
**Rationale:** Browser camera access and client-side landmark extraction represent the core deployment premise. Establishing this early verifies that MediaPipe Tasks Vision JS runs smoothly on CPU before investing time in machine learning training.  
**Delivers:** React + Vite application with webcam feed, horizontal mirror toggle, permission error boundaries, Web Worker scaffolding, and 30 FPS client-side 21-landmark hand tracking with canvas skeleton overlay.  
**Addresses:** CAM-01, LND-01, DEP-01 (partial).  
**Avoids:** Pitfall 9 (Browser thread freezing; establishes Web Worker and COOP/COEP headers upfront).

### Phase 2: Deterministic Normalization & Mathematical Parity Rig
**Rationale:** Normalization math is the contract between Python training and browser JavaScript inference. If normalization changes later, all trained models become invalid. Establishing identical math and automated cross-language tests before training prevents costly model retraining.  
**Delivers:** Dual implementations of translation centering (wrist origin) and rigid palm bone scale normalization (Landmark 0 to 9 distance) in Python and TypeScript, with a shared test fixture suite verifying numeric parity within $10^{-5}$ tolerance.  
**Addresses:** LND-02.  
**Avoids:** Pitfall 2 (Over-invariance orientation stripping), Pitfall 3 (Bounding-box scale distortion), Pitfall 4 (Python/Browser parity mismatch).

### Phase 3: Static Alphabet Modeling & Browser CPU Deployment
**Rationale:** A simple, high-confidence model proves the end-to-end perception-to-inference loop. Validating that PyTorch weights export cleanly to ONNX and run in the browser via ONNX Runtime Web on CPU unlocks the core user experience.  
**Delivers:** Landmark extraction pipeline on Kaggle ASL Alphabet (with signer-aware partitioning), trained PyTorch MLP classifier for 24 static letters, exported ONNX Opset 17 model, and on-device WASM CPU inference running inside the Web Worker.  
**Addresses:** ALP-01, DEP-01.  
**Avoids:** Pitfall 1 (Signer leakage on alphabet data), Pitfall 9 (Single-threaded WASM fallback).

### Phase 4: Stateful Fingerspelling Sequence Decoder & Dynamic Letters
**Rationale:** High-accuracy static classifiers are practically unusable without temporal debouncing. Furthermore, completing the full A–Z alphabet requires handling movement-defined letters (J and Z) via temporal sequence modeling.  
**Delivers:** Finite State Machine (FSM) sequence decoder with rolling-window majority voting, hold duplicate suppression, and 400ms cooldown; interactive UI buffer with SPACE, BACKSPACE, and CLEAR controls; and a dedicated 2D trajectory classifier for dynamic letters J and Z.  
**Addresses:** ALP-02, BUF-01.  
**Avoids:** Pitfall 5 (Naive frame flooding and epenthetic false positives), Pitfall 6 (Treating dynamic letters J/Z as static poses).

### Phase 5: Isolated Vocabulary Recognition (WLASL100 Baseline)
**Rationale:** Whole-word signs expand capability beyond fingerspelling into true ASL vocabulary. Because temporal signs span 30–60 frames and require two-hand modeling, this phase builds on the stable feature extraction and buffer infrastructure from Phases 1–4.  
**Delivers:** Dataset audit script (`yt-dlp`) handling WLASL link rot; feature pipeline with explicit hand presence masks; PyTorch GRU/BiLSTM temporal model trained on WLASL100; ONNX export; and browser sliding queue with "Push-to-Sign" bounding trigger.  
**Addresses:** SGN-01.  
**Avoids:** Pitfall 8 (WLASL link rot and class imbalance), Pitfall 10 (Naive zero-padding of missing hands).

### Phase 6: Structured Intermediate Representation & Guardrailed LLM Interpretation
**Rationale:** Downstream semantic interpretation requires reliable, structured input data. Establishing the intermediate JSON contract guarantees that vision errors are decoupled from NLP translation, keeping LLM credentials secure on the backend.  
**Delivers:** Typed intermediate JSON schema (`INT-01`); stateless FastAPI backend service; constrained few-shot system prompt with temperature $\le 0.2$ and anti-hallucination rules; dual-channel UI displaying raw glosses side-by-side with English text; and browser Web Speech API audio playback.  
**Addresses:** INT-01, LLM-01.  
**Avoids:** Pitfall 7 (Autoregressive LLM hallucination and negation dropping), Security Pitfalls (API key leakage, raw video egress).

### Phase 7: Signer-Independent Academic Evaluation, Documentation & Hardening
**Rationale:** Academic rigor requires transparent, reproducible benchmarks on unseen signers, dataset cards, and performance profiling across devices.  
**Delivers:** Evaluation suite reporting Signer-Independent Macro-F1, per-class confusion matrices, Character Error Rate (CER), Word Error Rate (WER), and CPU latency/FPS profiling; comprehensive DATASET_CARD.md documentation; and end-to-end system hardening.  
**Addresses:** EVAL-01, DOC-01.  
**Avoids:** Pitfall 1 (Unverified generalization claims; enforces real evaluation on unseen signers).

---

### Phase Ordering Rationale

- **Perception & Normalization First (Phases 1–2):** Establishes the browser execution environment and mathematical foundation. Machine learning models cannot be safely trained until the feature extraction and normalization rules are frozen.
- **Static Before Dynamic (Phases 3–4):** Static single-frame letters (Phase 3) prove the PyTorch $\rightarrow$ ONNX $\rightarrow$ WASM deployment path with minimal complexity. Dynamic letters (J/Z) and sequence buffering (Phase 4) introduce temporal state machines on top of proven single-frame features.
- **Fingerspelling Before Isolated Signs (Phases 4–5):** Fingerspelling uses single hands and predictable character sets. Isolated whole-word signs (WLASL100) introduce two-hand coordination, missing-hand masking, video link degradation, and clip boundary spotting.
- **Vision Before Interpretation (Phases 5–6):** LLM prompt engineering requires real, representative gloss sequences generated by the vision recognizer rather than fabricated strings.
- **Evaluation as the Final Validation Gate (Phase 7):** Comprehensive academic benchmarking on unseen signers and latency profiling ensures the completed system satisfies CSE/AI-ML standards.

---

### Research Flags

**Phases likely needing deeper research during planning (`/gsd-plan-phase --research-phase`):**
- **Phase 4 (Dynamic Letters J/Z):** Requires investigating the exact 2D trajectory feature representation (displacement deltas vs. absolute coordinate sequences) and optimal window duration (15–30 frames) for stroke classification across varying signing speeds.
- **Phase 5 (Isolated Vocabulary & WLASL100):** Requires auditing current WLASL video link availability via `yt-dlp`, identifying surviving classes with $\ge 8$ instances, and evaluating the trade-offs between manual "Push-to-Sign" vs. automated hand-velocity boundary detection.
- **Phase 7 (Signer-Independent Generalization):** Requires inspecting the ASL Citizen dataset split conventions and defining automated CER/WER evaluation scripts on live-recorded or segmented test sets.

**Phases with standard, well-documented patterns (skip research-phase):**
- **Phase 1 (Foundation & Camera):** Standard React, Vite, HTML5 `getUserMedia`, and MediaPipe Tasks Vision JS documentation.
- **Phase 2 (Parity Rig):** Pure mathematical functions (translation and Euclidean distance scaling) with unit test assertions.
- **Phase 3 (Static MLP & ONNX Export):** Well-documented PyTorch MLP architecture and standard `torch.onnx.export` opset 17 patterns.
- **Phase 6 (FastAPI LLM Proxy):** Standard FastAPI async REST endpoints, Pydantic v2 schema validation, and HTTPX proxying with few-shot prompting.

---

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| **Stack** | HIGH | Official documentation verified for MediaPipe Tasks Vision JS, ONNX Runtime Web WASM SIMD, PyTorch 2.5/2.6 ONNX export, and FastAPI/Pydantic v2. |
| **Features** | HIGH | Explicit boundaries grounded in peer-reviewed benchmarks (WLASL, ASL Citizen) and Deaf community critiques regarding assistive technology ethics. |
| **Architecture** | HIGH | Standard high-performance browser architecture using Web Workers for zero-copy frame processing, FSM debouncing, and secure server-side LLM proxying. |
| **Pitfalls** | HIGH | Exhaustive analysis of empirical failure modes (signer leakage, orientation stripping, scale distortion, frame flooding, link rot, and WASM threading). |

**Overall confidence:** HIGH

### Gaps to Address During Implementation

- **WLASL Surviving Video Yield:** Public WLASL download scripts suffer 25–40% link rot. The exact number of available videos for WLASL100 must be audited during Phase 5, and Kaggle/research mirrors should be prepared as fallbacks.
- **Web Worker Cross-Origin Isolation in Diverse Environments:** While Vite local development easily sets COOP/COEP headers, production hosting platforms (GitHub Pages, Vercel, Render) require custom header configuration or service worker fallbacks to ensure multi-threaded WASM execution.
- **ASL Citizen Alignment with MediaPipe:** ASL Citizen provides diverse signers but consists of unsegmented or variable-quality webcam recordings. Landmark extraction success rates across varied lighting and skin tones must be verified during evaluation.

---

## Sources

### Primary (HIGH confidence)
- **Google AI Edge MediaPipe Tasks Vision:** Hand Landmarker Web JS & Python API specifications ([ai.google.dev](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)).
- **Microsoft ONNX Runtime Web:** WASM execution provider, SIMD optimization, and multi-threading architecture ([onnxruntime.ai](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)).
- **PyTorch ONNX Documentation:** Dynamic axes, constant folding, and recurrent network export for Opset 17 ([pytorch.org](https://pytorch.org/docs/stable/onnx.html)).
- **WLASL Dataset & Benchmark Paper:** Li et al., *"Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison"*, WACV 2020.
- **ASL Citizen Benchmark Paper:** Desai et al., *"ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition"*, NeurIPS 2023.
- **FastAPI & Pydantic v2 Documentation:** Async ASGI patterns and Rust-backed validation ([fastapi.tiangolo.com](https://fastapi.tiangolo.com/)).

### Secondary (MEDIUM confidence)
- **Deaf Community Assistive Technology Statements:** World Federation of the Deaf (WFD) & WASLI guidelines on automated sign translation and disability dongle critiques.
- **HCI Gesture Debouncing Literature:** Sliding-window majority voting and finite state machine debouncing for interactive perceptual interfaces.
- **ACL / NeurIPS SLT Findings:** Hallucination mitigation in sign language gloss-to-text translation using constrained LLM system prompts.

### Tertiary (LOW confidence / Gaps to validate)
- **WLASL Scraping Mirrors:** Current live availability rates of YouTube/Vimeo links in `WLASL_v0.3.json` (requires empirical audit script).

---
*Research completed: 2026-11-24*  
*Ready for roadmap: yes*  
