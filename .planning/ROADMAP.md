# Roadmap: ASL Interpreter

## Overview

The ASL Interpreter delivers an academic, privacy-preserving machine learning system that recognizes real-time American Sign Language (ASL) fingerspelling and isolated vocabulary directly in the web browser on consumer CPU hardware, translating recognized glosses into natural English via a secure language model proxy. The roadmap progresses through six cohesive, goal-backward delivery phases: starting from client-side webcam ingestion, 21 3D hand landmark tracking, and deterministic normalization with cross-language parity; advancing to static alphabet classification executed in Web Workers via ONNX Runtime Web WASM; adding temporal sequence debouncing, buffer editing controls, and dynamic trajectory recognition for letters J and Z; expanding to isolated vocabulary recognition on the WLASL100 baseline with Push-to-Sign boundary controls; integrating structured intermediate JSON records with a hallucination-guarded FastAPI LLM translation proxy and Web Speech audio playback; and culminating in rigorous signer-independent academic evaluation benchmarks and transparent dataset provenance documentation.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

- [x] **Phase 1: Camera Ingestion, Landmark Perception & Normalization Pipeline** - Horizontal mirrored video capture, client-side 21 3D hand tracking, zero-streaming privacy enforcement, and deterministic normalization with cross-language parity (completed 2026-11-24)
- [x] **Phase 2: Static Alphabet Modeling & CPU Browser Inference** - PyTorch training, ONNX Opset 17 export, and real-time WASM CPU inference for 24 static letters with idle rejection (completed 2026-11-25)
- [x] **Phase 3: Stateful Fingerspelling Buffer & Dynamic Letter Recognition** - Sliding-window voting decoder, refractory debouncing, buffer editing controls, and temporal modeling for J and Z (completed 2026-12-10)
- [x] **Phase 4: Isolated Vocabulary Recognition** - Bounded clip recognition for WLASL100 core vocabulary using Push-to-Sign boundary controls and out-of-vocabulary rejection (completed 2026-12-11)
- [ ] **Phase 5: Intermediate Representation & Guardrailed LLM Interpretation** - Structured intermediate JSON schema, secure FastAPI proxy, constrained few-shot English translation, and Web Speech TTS
- [ ] **Phase 6: Signer-Independent Academic Evaluation & Provenance** - Macro-F1, confusion matrices, CER/WER metrics, CPU latency benchmarks, and complete DATASET_CARD.md provenance

## Phase Details

### Phase 1: Camera Ingestion, Landmark Perception & Normalization Pipeline
**Goal**: As a user, I want to view a mirrored webcam feed and track 21 3D hand landmarks in real time with skeleton overlay, so that I can process deterministically normalized landmarks with Python/TypeScript parity.
**Mode:** mvp
**Depends on**: Nothing (first phase)
**Requirements**: CAM-01, CAM-02, CAM-03, LND-01, LND-02, LND-03, LND-04, DEP-03
**Success Criteria** (what must be TRUE):
  1. User can grant camera permissions, switch between connected video inputs, and view a horizontally mirrored live preview with non-blocking alerts if access is denied, disconnected, or hands drift out of frame.
  2. User can toggle a visual skeleton canvas overlay on top of the webcam feed showing 21 3D joint landmarks per hand tracking movements smoothly in real time.
  3. Raw camera frames stay confined to local browser memory and are garbage collected immediately without transmitting video to any external service.
  4. Automated test suite asserts mathematical normalization parity (< 1e-4 float tolerance) between Python training pipelines and TypeScript browser code for wrist translation and rigid palm bone scaling.
**Plans**: 3/3 plans complete

Plans:
**Wave 1**
- [x] 01-01-PLAN.md — Deterministic Normalization Core & Cross-Language Parity Rig

**Wave 2** *(blocked on Wave 1 completion)*
- [x] 01-02-PLAN.md — Camera Ingestion, Mirrored Preview & Zero-Streaming Privacy Boundary

**Wave 3** *(blocked on Wave 2 completion)*
- [x] 01-03-PLAN.md — Real-Time MediaPipe Hand Landmark Perception & Interactive Skeleton Overlay
**UI hint**: yes

### Phase 2: Static Alphabet Modeling & CPU Browser Inference
**Goal**: As a user, I want to hold static ASL alphabet handshapes in front of the camera, so that I receive immediate, confident letter classifications on CPU without UI lag while resting or uncertain poses are detected as idle.
**Mode:** mvp
**Depends on**: Phase 1
**Requirements**: ALP-01, ALP-03, DEP-01, DEP-02
**Success Criteria** (what must be TRUE):
  1. User holding any of the 24 static ASL alphabet handshapes (A–Z excluding J and Z) receives an immediate predicted letter and confidence score rendered in the UI.
  2. User lowering their hands or holding ambiguous/transitional handshapes causes the system to enter an idle or uncertain state (< 0.70 confidence) without firing false letter classifications.
  3. Neural network inference executes locally on consumer CPU hardware via ONNX Runtime Web WASM with SIMD optimization inside a dedicated Web Worker, maintaining >= 20-30 FPS without main thread stutter.
**Plans**: 3/3 plans complete

Plans:
**Wave 1**
- [x] 02-01-PLAN.md — PyTorch Alphabet MLP Training, Symmetric Hand Augmentation & ONNX Parity Export

**Wave 2** *(blocked on Wave 2 completion)*
- [x] 02-02-PLAN.md — Web Worker WASM Inference Engine, Drop-Frame Pipeline & Zero-Presence Bypass

**Wave 3** *(blocked on Wave 2 completion)*
- [x] 02-03-PLAN.md — Real-Time Letter Recognition Card, Sensitivity Slider & Dashboard Integration
**UI hint**: yes

### Phase 3: Stateful Fingerspelling Buffer & Dynamic Letter Recognition
**Goal**: User can spell words fluently into an editable text buffer with candidate preview and debounced output, including movement-defined letters J and Z.
**Mode:** mvp
**Depends on**: Phase 2
**Requirements**: ALP-02, BUF-01, BUF-02, BUF-03
**Success Criteria** (what must be TRUE):
  1. User signing dynamic letters J and Z with motion strokes receives correct classifications via temporal trajectory sequence modeling.
  2. User holding a continuous handshape receives exactly one committed character via temporal majority voting and refractory debouncing rather than repeated character flooding.
  3. User sees a real-time candidate letter preview before commitment and can modify the accumulated fingerspelling buffer using interactive SPACE, BACKSPACE/DELETE, CLEAR, and PAUSE controls via UI buttons or keyboard shortcuts.
**Plans**: 8/8 plans complete (6 executed + 2 gap-closure)

Plans:
**Wave 1**
- [x] 03-01-PLAN.md — Cross-Language 140-Float Trajectory Features & Guided J/Z Landmark Recorder
- [x] 03-02-PLAN.md — Inference Contracts, Stateful SequenceDecoder, Buffer Controls & Opt-In Web Audio Cue

**Wave 2** *(blocked on Wave 1 completion)*
- [x] 03-03-PLAN.md — Dynamic J/Z Synthetic Bootstrap, DynamicJZGRU Training & ONNX Opset 17 Export
- [x] 03-04-PLAN.md — FingerspellingBuffer, DecoderControls, ErrorBoundary & LiveAlphabetCard UI-SPEC Polish

**Wave 3** *(blocked on Wave 2 completion)*
- [x] 03-05-PLAN.md — Dual Static/Dynamic Web Worker Inference & Camera-Stop Classifier Standby Reset

**Wave 4** *(blocked on Wave 3 completion)*
- [x] 03-06-PLAN.md — Camera/Status UI Polish, Full Dashboard Integration & Zero-Streaming Privacy Audit

**Gap Closure (Wave 1)**
- [x] 03-07-PLAN.md — Strict 120ms Release Gap, Buffer Edit/Clear Guards & Runtime React Lifecycle Tests
- [x] 03-08-PLAN.md — Non-Finite Static Tensor Guards & Optimized-Python (python -O) Quality/Parity Gates
**UI hint**: yes

### Phase 4: Isolated Vocabulary Recognition
**Goal**: User can perform whole-word ASL signs from the WLASL100 vocabulary using Push-to-Sign recording, receiving accurate gloss predictions while out-of-vocabulary motions are rejected as Unknown.
**Mode:** mvp
**Depends on**: Phase 3
**Requirements**: SGN-01, SGN-02, SGN-03
**Success Criteria** (what must be TRUE):
  1. User can explicitly trigger recording boundaries for isolated signs using a Push-to-Sign control (spacebar hold or UI button) with clear visual recording state indicators.
  2. User performing an isolated sign from the WLASL100 core vocabulary receives the corresponding predicted sign gloss upon clip completion.
  3. User performing an untrained gesture or low-confidence motion receives an explicit "Unknown/Other" status rather than a forced misclassification.
**Plans**: 3/3 plans complete

Plans:
**Wave 1**
- [x] 04-01-PLAN.md — Offline WLASL100 Clip Resampler, WlaslBiGRU Model, Synthetic/Real Pipeline & ONNX Opset 17 Export
- [x] 04-02-PLAN.md — Browser Clip Resampler, Dual-Gate Unknown/Other Rejection & inference.worker.ts Vocab Extension

**Wave 2** *(blocked on Wave 1 completion)*
- [x] 04-03-PLAN.md — Mode Switcher, Push-to-Sign Hook & UI, VocabularyCard, App.tsx Integration & Privacy Audit
**UI hint**: yes

### Phase 5: Intermediate Representation & Guardrailed LLM Interpretation
**Goal**: User can inspect and edit their recognized token stream, request a secure AI interpretation into fluent English with hallucination guardrails, and listen to the translated output via text-to-speech.
**Mode:** mvp
**Depends on**: Phase 4
**Requirements**: INT-01, INT-02, LLM-01, LLM-02, LLM-03, TTS-01
**Success Criteria** (what must be TRUE):
  1. User can view and edit accumulated recognition tokens with timestamps and confidence scores in a dedicated UI panel before sending them for translation.
  2. User can submit recognized token sequences to the FastAPI backend and receive a fluent English translation generated by a constrained few-shot LLM prompt (temperature <= 0.2) without exposing API keys to the browser.
  3. User sees the English translation displayed side-by-side with raw recognized tokens, clearly labeled as an "AI Interpretation" to distinguish computer vision facts from language generation.
  4. User can trigger audio playback of the translated English sentence using browser text-to-speech via the Web Speech API.
**Plans**: TBD
**UI hint**: yes

### Phase 6: Signer-Independent Academic Evaluation & Provenance
**Goal**: Evaluators and researchers can verify system accuracy on unseen signers, review latency and error benchmarks, and inspect complete dataset provenance documentation.
**Mode:** mvp
**Depends on**: Phase 5
**Requirements**: EVAL-01, EVAL-02, DOC-01
**Success Criteria** (what must be TRUE):
  1. Evaluator can run automated evaluation pipelines computing Macro-Precision, Macro-Recall, Macro-F1, and per-class confusion matrices across strictly partitioned, unseen signer test sets.
  2. Evaluator can inspect automated benchmark reports showing Character Error Rate (CER) for fingerspelling, Word Error Rate (WER) for vocabulary, and end-to-end CPU latency/FPS measurements under consumer hardware limits.
  3. Evaluator can review a comprehensive DATASET_CARD.md documenting source URLs, licenses, citations, sample distributions, and split methodology across all training and evaluation datasets.
**Plans**: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5 → 6

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Camera Ingestion, Landmark Perception & Normalization Pipeline | 3/3 | Complete    | 2026-11-24 |
| 2. Static Alphabet Modeling & CPU Browser Inference | 3/3 | Complete    | 2026-11-25 |
| 3. Stateful Fingerspelling Buffer & Dynamic Letter Recognition | 8/8 | Complete    | 2026-12-10 |
| 4. Isolated Vocabulary Recognition | 3/3 | Complete    | 2026-12-11 |
| 5. Intermediate Representation & Guardrailed LLM Interpretation | 0/TBD | Not started | - |
| 6. Signer-Independent Academic Evaluation & Provenance | 0/TBD | Not started | - |
