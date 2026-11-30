# Requirements: ASL Interpreter

**Defined:** 2026-11-24  
**Core Value:** A reproducible, honest end-to-end perception-to-deployment pipeline connecting webcam landmark extraction, static and temporal sign recognition, sequence decoding, and CPU browser inference with server-side LLM interpretation.

---

## v1 Requirements

Requirements for initial release. Each maps to roadmap phases.

### Camera & Video Ingestion

- [x] **CAM-01**: User can grant webcam permissions and view a live, horizontally mirrored video preview in the browser
- [x] **CAM-02**: User can select among available connected camera video devices via a dropdown selector
- [x] **CAM-03**: User receives clear non-blocking visual alerts when camera permission is denied, disconnected, or hands drift out of frame

### Hand Landmark Perception & Normalization

- [x] **LND-01**: System extracts 21 3D landmarks (x, y, z) per hand for up to two hands locally in JavaScript via MediaPipe Tasks Vision
- [x] **LND-02**: User can toggle a visual skeleton canvas overlay on top of the webcam feed showing detected landmark joints and connections
- [x] **LND-03**: System normalizes hand landmarks deterministically via wrist translation (joint 0 at origin) and anatomical palm bone scaling (joint 0 to joint 9 distance)
- [x] **LND-04**: Automated test suite asserts mathematical normalization parity (< 1e-4 float tolerance) between Python training pipelines and TypeScript browser code

### Alphabet & Dynamic Letter Recognition

- [x] **ALP-01**: System classifies 24 static ASL alphabet letters (A–Z excluding J and Z) from normalized hand landmarks with predicted label and confidence score
- [ ] **ALP-02**: System recognizes dynamic letters J and Z using a temporal trajectory sequence model over a rolling multi-frame window
- [x] **ALP-03**: System detects an idle or uncertain state when confidence falls below threshold (< 0.70) or hands are lowered, preventing spurious letter classifications

### Stateful Sequence Decoding & Word Construction

- [ ] **BUF-01**: Stateful sequence decoder uses temporal majority voting (minimum consecutive stable frames) and refractory cooldown to emit exactly one character per deliberate pose
- [ ] **BUF-02**: User can view a real-time candidate letter preview before the character is committed to the text buffer
- [ ] **BUF-03**: User can edit the accumulated fingerspelling buffer via interactive SPACE, BACKSPACE/DELETE, CLEAR, and PAUSE controls (both UI buttons and keyboard shortcuts)

### Isolated Vocabulary Recognition

- [ ] **SGN-01**: System classifies isolated ASL vocabulary signs from bounded temporal landmark clips across the WLASL100 core vocabulary subset
- [ ] **SGN-02**: User can explicitly trigger sign recording boundaries using a Push-to-Sign control (spacebar hold or UI button) with visual recording state feedback
- [ ] **SGN-03**: System explicitly rejects out-of-vocabulary or low-confidence gestures with an Unknown/Other status rather than forcing a false positive match

### Intermediate Representation & LLM Interpretation

- [ ] **INT-01**: System compiles recognized letters and glosses into a structured, versioned intermediate JSON record with timestamps and confidence scores
- [ ] **INT-02**: User can review, edit, or reject the recognized token sequence in a dedicated UI panel before sending it for translation
- [ ] **LLM-01**: FastAPI backend endpoint securely proxies structured JSON token sequences to an LLM provider without exposing API keys to the client
- [ ] **LLM-02**: LLM translates recognized glosses into natural English using a constrained few-shot system prompt with temperature <= 0.2 and explicit anti-hallucination guardrails
- [ ] **LLM-03**: System displays English translation side-by-side with raw recognized tokens and clearly marks output as an AI Interpretation
- [ ] **TTS-01**: User can trigger text-to-speech audio playback of the interpreted English sentence via browser Web Speech API

### Browser CPU Deployment & Performance

- [x] **DEP-01**: Model inference executes locally in the web browser on consumer CPU hardware using ONNX Runtime Web WASM with SIMD optimization
- [x] **DEP-02**: MediaPipe landmark extraction and ONNX model evaluation run in a dedicated Web Worker to maintain UI fluidity at >= 20-30 FPS without main thread blocking
- [x] **DEP-03**: System enforces zero video streaming: raw camera frames never leave local browser memory and are garbage collected immediately

### Academic Evaluation & Provenance

- [ ] **EVAL-01**: Evaluation pipeline computes Macro-Precision, Macro-Recall, Macro-F1, and per-class confusion matrices using strict signer-independent splits
- [ ] **EVAL-02**: Evaluation pipeline reports Character Error Rate (CER) for fingerspelling, Word Error Rate (WER) for vocabulary, and end-to-end CPU latency benchmarks
- [ ] **DOC-01**: Project maintains DATASET_CARD.md documentation recording source URLs, licenses, citations, sample distributions, and split methodology for all datasets

---

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### Advanced Interaction & Segmentation

- **SEG-01**: Automated motion-energy sign boundary detection replacing manual push-to-sign triggers
- **CAL-01**: 30-second user calibration routine adapting normalization to individual signer hand proportions

### Multimodal Perception

- **MLT-01**: Integration of MediaPipe Pose landmarks for body-relative sign location
- **MLT-02**: Integration of MediaPipe Face Mesh landmarks for grammatical non-manual markers (eyebrow raise, head tilt)

### Continuous Translation Research

- **CNT-01**: Continuous sign language recognition (CSLR) exploration on How2Sign corpus using CTC or sequence-to-sequence transformers

---

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| Unrestricted Continuous Conversational ASL Translation | High linguistic complexity; hand landmarks capture < 40% of continuous discourse; deferred to advanced research |
| Streaming Raw Video Frames to Cloud / External Multimodal LLMs | Severe privacy violation, high latency (> 1.5s), and unreliable generalist LLM video sign interpretation |
| Direct End-to-End Black-Box Video-to-Text Translation | Conflates CV errors with NLP errors; prevents user error inspection and intermediate token correction |
| Smart Glove Hardware (Wearable Sensors) | Burdensome, expensive, stigmatizing "disability dongle" rejected by Deaf community; ubiquitous webcams preferred |
| 3D Animated Signing Avatars (Reverse English-to-ASL) | Distinct animation domain; poorly rendered avatars are unnatural, uncanny, and culturally rejected |
| Automatic Frame-by-Frame Character Appending | Floods text buffer at 30 FPS; resolved by stateful majority voting and cooldown debouncing |
| Unbounded Open-Vocabulary Sign Recognition | Extreme class confusion and model bloat; scoped to complete A–Z fingerspelling and WLASL100 core vocabulary |
| Replacing Certified Professional Interpreters | High-stakes safety and ethical risks; project is an educational and academic perception engineering prototype |

---

## Traceability

Which phases cover which requirements. Populated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| CAM-01 | Phase 1 | Complete |
| CAM-02 | Phase 1 | Complete |
| CAM-03 | Phase 1 | Complete |
| LND-01 | Phase 1 | Complete |
| LND-02 | Phase 1 | Complete |
| LND-03 | Phase 1 | Complete |
| LND-04 | Phase 1 | Complete |
| ALP-01 | Phase 2 | Complete |
| ALP-02 | Phase 3 | Gaps Found |
| ALP-03 | Phase 2 | Complete |
| BUF-01 | Phase 3 | Gaps Found |
| BUF-02 | Phase 3 | Gaps Found |
| BUF-03 | Phase 3 | Gaps Found |
| SGN-01 | Phase 4 | Pending |
| SGN-02 | Phase 4 | Pending |
| SGN-03 | Phase 4 | Pending |
| INT-01 | Phase 5 | Pending |
| INT-02 | Phase 5 | Pending |
| LLM-01 | Phase 5 | Pending |
| LLM-02 | Phase 5 | Pending |
| LLM-03 | Phase 5 | Pending |
| TTS-01 | Phase 5 | Pending |
| DEP-01 | Phase 2 | Complete |
| DEP-02 | Phase 2 | Complete |
| DEP-03 | Phase 1 | Complete |
| EVAL-01 | Phase 6 | Pending |
| EVAL-02 | Phase 6 | Pending |
| DOC-01 | Phase 6 | Pending |

**Coverage:**
- v1 requirements: 28 total
- Mapped to phases: 28
- Unmapped: 0 ✓

---
*Requirements defined: 2026-11-24*
*Last updated: 2026-11-24 after roadmap creation*
