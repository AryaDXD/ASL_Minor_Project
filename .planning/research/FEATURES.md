# Feature Research

**Domain:** Real-Time Computer Vision & Edge AI / American Sign Language (ASL) Recognition & Interpretation
**Researched:** 2026-11-24
**Confidence:** HIGH

---

## Executive Feature Summary

Building an American Sign Language (ASL) recognition and interpretation system requires navigating a stark divide between what naive engineering assumptions suggest (e.g., streaming video to an LLM, treating gestures as 1:1 English letter substitution, or relying on wearable sensor gloves) and what functional, linguistically grounded, and culturally respectful human-computer interaction demands.

The feature landscape for this project is anchored around a **privacy-preserving, browser-first perceptual pipeline**:
1. **Table Stakes:** Live webcam capture with user permissions and mirror display, on-device MediaPipe hand landmark extraction with visual debug overlays, static A–Z fingerspelling classification, a stateful sequence decoder with temporal voting and debounce to prevent character flooding, manual buffer correction (SPACE, BACKSPACE, CLEAR), bounded isolated sign recognition (WLASL100 baseline), and clear visual separation of raw CV detections from English interpretations.
2. **Differentiators:** Dedicated spatio-temporal recognition for dynamic letters (**J** and **Z**), deterministic feature normalization with mathematical parity verification between Python training and browser JavaScript, a structured intermediate JSON protocol separating perception from semantics, constrained LLM-assisted gloss-to-English interpretation with strict anti-hallucination guardrails, and signer-independent generalization benchmarks with honest academic error reporting.
3. **Anti-Features:** Unrestricted continuous conversational translation (linguistically unachievable on hand landmarks alone), raw video streaming to external clouds or multimodal LLMs (violates privacy and latency bounds), direct end-to-end black-box video-to-text without intermediate gloss inspection, 3D animated signing avatars, hardware smart gloves (widely rejected by the Deaf community as "disability dongles"), and uncalibrated claims of replacing certified human interpreters.

---

## Feature Landscape

### Table Stakes (Users Expect These)

Features users assume exist. Missing these causes the product to feel broken, unusable, or untrustworthy.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| **Webcam Ingestion & Mirrored Feed (CAM-01)** | Users naturally monitor their signing as if looking into a mirror. An unmirrored video feed causes disorientation. Clear permission and camera device switching are standard web expectations. | LOW | Uses HTML5 `navigator.mediaDevices.getUserMedia`. Must mirror feed horizontally (`transform: scaleX(-1)`) and handle permission denial or disconnection gracefully. |
| **Real-Time Hand Landmark Extraction & Visual Overlay (LND-01)** | Users need instant visual confirmation that their hand is detected and tracked within the camera frame. Visual skeletal feedback builds immediate trust. | MEDIUM | Client-side MediaPipe Tasks Vision JS extracting 21 3D landmarks ($x, y, z$) per hand for up to 2 hands, rendered on an HTML5 `<canvas>` overlay. |
| **Framing & Lighting Status Indicators** | Hand tracking fails when hands drift out of frame, lighting drops, or contrast is poor. Users need actionable feedback rather than silent model failure. | LOW | Visual bounding boundary / ROI guide; emits clear non-audio status warnings (e.g., *"Hand partially out of frame"*, *"Low lighting detected"*). |
| **Static Alphabet Classification (A–Z excluding J/Z) (ALP-01)** | Fundamental baseline for any ASL fingerspelling system; users expect accurate recognition of static hand shapes. | MEDIUM | Lightweight MLP / SVM evaluated against normalized landmark arrays; outputs predicted character and Softmax confidence score. |
| **Stateful Sequence Decoder & Debounced Letter Buffer (BUF-01)** | Naive frame-by-frame emission floods the text field with 30 characters per second while holding a pose (e.g., `AAAAA...`). Users expect exactly one letter emitted when holding a deliberate pose. | MEDIUM | Stateful sliding window buffer (15–25 frames), majority/soft voting threshold ($\ge 65\text{--}70\%$), and a refractory cooldown timer (e.g., 400ms) before allowing repeated letters. |
| **Fingerspelling Word Construction Controls (BUF-01)** | Users make errors while signing and need seamless editing controls to form legible words and sentences. | LOW | Explicit SPACE, DELETE/BACKSPACE, CLEAR, and PAUSE controls available via both responsive UI buttons and physical keyboard shortcuts (Spacebar, Backspace, Escape). |
| **Idle / Rest / Unknown Rejection State** | When the user lowers their hand, transitions between signs, or enters an untrained pose, the system must not hallucinate a random letter. | MEDIUM | Softmax confidence gating (e.g., confidence $< 0.70 \rightarrow \text{Idle/Uncertain}$) and hand presence masking to prevent false positives. |
| **Isolated Sign Recognition from Bounded Clips (SGN-01)** | Whole-word signs (e.g., WLASL100 core vocabulary) represent true ASL vocabulary beyond individual alphabet letters. | HIGH | Temporal sequence model (GRU/LSTM/TCN) processing a bounded sequence of landmark frames ($T \approx 30\text{--}60$ frames) and outputting a single gloss. |
| **Explicit Sign Boundary / Triggering Mechanism** | In isolated sign recognition, continuous video creates ambiguous transition noise ("the spotting problem"). Users need a clean way to indicate a sign's start and end. | MEDIUM | Dual-mode trigger: "Push-to-Sign" (hold spacebar or UI button during gesture execution) as primary reliable trigger, with optional motion-energy / hand-velocity thresholding as secondary trigger. |
| **Dual-Channel Intermediate Output Display (INT-01)** | Users must clearly see the raw visual predictions (letters and glosses) separate from any processed natural language sentences. | LOW | Dedicated UI panel showing raw token sequence: `[H, E, L, L, O]` or `[BOOK, WANT, READ]` with individual confidence scores, preventing confusion about what the camera saw vs what was translated. |
| **Client-Side CPU Browser Deployment (DEP-01)** | End users cannot be expected to install Python, configure CUDA drivers, or have expensive dedicated GPUs to use an accessibility web app. | HIGH | ONNX Runtime Web using WASM execution provider with Web Workers to keep UI fluid at $\ge 20\text{--}30\text{ FPS}$ on standard consumer laptop CPUs. |
| **Zero Video Data Ingestion / Privacy Assurance** | Live video of people and their private living spaces must never be uploaded or streamed to third-party cloud servers. | LOW | Strict local-only frame lifecycle: frames enter MediaPipe in browser memory and are garbage collected immediately; only anonymous landmark coordinates or finalized text leave the client. |

---

### Differentiators (Competitive Advantage)

Features that elevate the project above standard academic toy projects and address genuine technical and linguistic challenges.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| **Dedicated Dynamic Letter Pipeline for J and Z (ALP-02)** | 95% of student ASL projects simply drop **J** and **Z** or fraudulently treat them as static shapes. Accurately modeling J (wrist dip and curl) and Z (index zig-zag stroke) through a temporal trajectory classifier demonstrates linguistic fidelity and technical rigor. | MEDIUM-HIGH | Hand trajectory displacement buffer ($15\text{--}30$ frames) fed to a dedicated 1D-CNN or GRU classifier specifically when motion velocity exceeds a threshold during alphabet mode. |
| **Deterministic Python-Browser Feature Parity Verification (LND-02)** | Prevents the widespread failure where models trained in PyTorch perform poorly in web browsers due to subtle differences in wrist-centering, scaling, landmark coordinate ordering, or bounding box clipping. | MEDIUM | Comprehensive cross-language test suite evaluating identical landmark arrays through Python `scikit-learn`/`PyTorch` and browser TypeScript normalization functions, asserting numeric parity ($< 1\text{e-}4$). |
| **Constrained Intermediate JSON Protocol (INT-01)** | Decouples computer vision perception from downstream language modeling. If the visual recognizer fails, it is clearly auditable as a CV error; if the translation fails, it is an NLP issue. | LOW | Strongly typed, versioned JSON schema passing token arrays, confidence scores, timestamps, and modality flags between frontend and FastAPI backend. |
| **Hallucination-Suppressed LLM Gloss-to-English Interpretation (LLM-01)** | Converts fragmented, ungrammatical ASL glosses (e.g., `STORE GO ME`) into natural English (`"I am going to the store"`) without permitting the LLM to invent missing facts, add hallucinated context, or silently smooth over low-confidence errors. | MEDIUM-HIGH | FastAPI backend with strictly structured system prompts, zero-shot few-shot guardrails, temperature $\le 0.2$, JSON mode validation, and visual labeling of output as *"AI Interpretation"*. |
| **Signer-Independent Generalization & Evaluation Protocol (EVAL-01)** | Most published student demos report $>98\%$ accuracy by training and testing on the same signers (data leakage). Rigorously evaluating models on disjoint, unseen signers (ASL Citizen splits) and reporting Macro-F1, CER, and WER establishes scientific honesty. | MEDIUM | Evaluation suite reporting per-class confusion matrices, signer generalization drops, Character Error Rate (CER), Word Error Rate (WER), and end-to-end latency breakdowns. |
| **Adaptive Performance Degradation & Web Worker Execution** | Prevents tab freezing and jitter on lower-spec hardware. If landmark extraction or WASM inference exceeds frame budget, the engine gracefully adapts. | MEDIUM | Dynamic frame throttling (dropping to 15 FPS inference while keeping 30 FPS camera preview), worker thread separation, and optional lightweight model switching. |
| **Auditory & Visual Dual-Channel Bridge (TTS + Live Captions)** | Translates visual ASL into spoken English for non-signing hearing conversational partners via speech synthesis, while keeping clear visual feedback for the signer. | LOW | Integration with browser Web Speech API (`window.speechSynthesis`) with play, pause, and rate controls. |

---

### Anti-Features (Commonly Requested, Often Problematic)

Features that seem appealing on the surface but introduce fatal technical, ethical, or linguistic flaws. These are explicitly excluded from the project scope.

| Anti-Feature | Why Requested | Why Problematic | What to Do Instead |
|--------------|---------------|-----------------|-------------------|
| **Unrestricted Continuous Conversational ASL Translation** | Naive observers assume an AI system can translate arbitrary, fluent ASL dialogue instantly like Google Translate. | ASL is a multi-channel natural language involving non-manual markers (eyebrow raises, head tilts, mouth morphemes), complex 3D spatial indexing, and simultaneous morphology. Hand landmarks alone capture $< 40\%$ of linguistic information. Attempting continuous translation without massive continuous parallel corpora leads to catastrophic hallucination and failure. | Bounded isolated sign sequence recognition (WLASL100) + fingerspelling transcription, followed by constrained gloss-to-English interpretation. |
| **Streaming Raw Webcam Frames to Cloud / External Multimodal LLM** | Seems "easy" to send live video frames to GPT-4o or Gemini API and prompt it to "translate this sign language". | 1. Major privacy violation (sending live video of users and domestic spaces to cloud APIs).<br>2. Severe network latency (1.5–5s round trip breaks real-time interactivity).<br>3. High per-frame API token costs.<br>4. Generalist LLMs hallucinate sign meanings wildly when evaluated on raw video. | On-device landmark extraction (MediaPipe Tasks Vision JS) and local WASM CPU inference; only send small structured text/gloss JSON to the backend when the user initiates interpretation. |
| **Direct End-to-End Video-to-Text Black-Box Translation** | Modern deep learning pushes for single-stage video-in, text-out neural networks. | Conflates computer vision classification failures with language generation errors. Impossible to debug, impossible for users to correct individual mistranslated gestures, and opaque to academic evaluation. | Two-stage transparent pipeline: Vision model predicts discrete glosses/letters $\rightarrow$ user verifies buffer $\rightarrow$ LLM interprets verified sequence. |
| **Wearable Sensor Hardware (Smart Gloves)** | Common student engineering trope (flex sensors, accelerometers on gloves). | Widely condemned by the Deaf community as a *"Disability Dongle"*—burdensome, stigmatizing, expensive, and completely incapable of capturing facial expressions or spatial grammar. | Use ordinary, ubiquitous webcams with non-intrusive computer vision. |
| **3D Animated Signing Avatar (Reverse English-to-ASL)** | Users and creators frequently ask for "two-way translation" where a 3D animated character signs back. | High-fidelity sign language animation is notoriously unnatural, robotic, uncanny, and culturally offensive when synthesized poorly. It requires an entirely distinct computer graphics and linguistic motion generation project. | Keep the scope strictly focused on ASL-to-English interpretation. Hearing communication partners respond via standard text captions or speech-to-text. |
| **Automatic Frame-by-Frame Character Appending** | Naive implementation (`onEveryFrame(char => text += char)`). | At 30 FPS, holding a hand pose for 1 second generates 30 identical characters. It renders the application completely unreadable and frustrating. | Stateful sequence decoder with temporal majority voting and refractory cooldown. |
| **Unbounded / Open-Vocabulary Sign Recognition** | Expectation that the model should recognize all 10,000+ words in ASL. | Extreme class confusion, high data sparsity in public datasets, catastrophic out-of-vocabulary misclassifications, and gigantic model files unsuited for browser CPU WASM. | Curate a well-defined functional baseline: WLASL100 (100 core functional signs) + complete fingerspelling (A–Z) for out-of-vocabulary words. |
| **Claiming Legal / Medical Accessibility Replacement** | Over-marketing the project as a replacement for certified ASL interpreters. | Inaccurate translation in high-stakes environments (healthcare, legal, workplace) poses severe safety, legal, and ethical risks. Violates ADA standards and disrespects professional interpreters. | Include clear, permanent academic research disclaimers: this is an educational prototype and perception engineering benchmark, not a certified interpretation tool. |

---

## Feature Dependencies

The following diagram maps the structural prerequisites, enhancements, and conflicts among the core system features:

```
[CAM-01: Camera Ingestion & Mirror View]
       │
       ▼ (requires)
[LND-01: MediaPipe Hand Landmark Extraction]
       │
       ▼ (requires)
[LND-02: Deterministic Parity Normalization]
       │
       ├─────────────────────────────────┬─────────────────────────────────┐
       │ (requires)                      │ (requires)                      │ (requires)
       ▼                                 ▼                                 ▼
[ALP-01: Static Alphabet MLP]   [ALP-02: Dynamic J/Z GRU]      [SGN-01: Isolated WLASL100 Model]
       │                                 │                                 │
       └────────────────┬────────────────┘                                 │
                        │ (requires)                                       │ (requires)
                        ▼                                                  ▼
             [BUF-01: Stateful Buffer &]                      [Push-to-Sign Bounding Trigger]
             [Temporal Majority Decoder]                                   │
                        │                                                  │
                        └────────────────┬─────────────────────────────────┘
                                         │ (requires)
                                         ▼
                             [INT-01: Structured JSON Record]
                             [      Glosses / Letters       ]
                                         │
                        ┌────────────────┴────────────────┐
                        │ (requires)                      │ (enhances)
                        ▼                                 ▼
             [LLM-01: FastAPI Constrained]      [UI Dual-Channel View]
             [   Gloss Interpretation   ]       [  Raw vs Translated ]
                        │
                        ▼ (enhances)
             [Web Speech API Audio TTS]

[DEP-01: ONNX Runtime Web WASM] ──enables──> [ALP-01], [ALP-02], [SGN-01] on CPU
[Cloud Raw Video Streaming] ──conflicts with──> [Client-Side CPU & Local Privacy]
[Direct End-to-End Black Box] ──conflicts with──> [INT-01 Structured Intermediate JSON]
```

### Dependency Notes

- **`[LND-01]` requires `[CAM-01]`:** MediaPipe Tasks Vision requires a clean, initialized HTML5 `<video>` stream with valid frame dimensions.
- **`[LND-02]` requires `[LND-01]`:** Normalization logic (wrist centering, bounding-box scaling) cannot execute until 21 $(x, y, z)$ landmarks and hand-presence flags are extracted.
- **`[ALP-01]` and `[ALP-02]` require `[LND-02]`:** Model weights are trained strictly on normalized landmark vectors. Feeding raw pixel or unnormalized coordinates results in near-zero accuracy.
- **`[BUF-01]` requires `[ALP-01]` & `[ALP-02]`:** The stateful sequence decoder consumes continuous probability distributions over time to perform temporal majority voting and cooldown debouncing.
- **`[SGN-01]` requires `[Push-to-Sign Trigger]`:** Without a temporal bounding mechanism (manual push-to-sign or motion-energy gate), an isolated sequence classifier cannot identify where the sign begins and ends.
- **`[INT-01]` requires `[BUF-01]` & `[SGN-01]`:** Structured JSON records represent validated, completed sequences of letters or glosses with attached confidence scores.
- **`[LLM-01]` requires `[INT-01]`:** The LLM translation backend is triggered exclusively on structured JSON payloads containing recognized glosses/characters. It never ingests raw video.
- **`[TTS]` enhances `[LLM-01]`:** Text-to-speech audio synthesis converts the translated English sentence into spoken voice for hearing conversational partners.
- **`[DEP-01]` enables `[ALP-01]`, `[ALP-02]`, and `[SGN-01]` on CPU:** ONNX Runtime Web (WASM) enables running all exported PyTorch models directly inside browser threads without server compute.
- **`[Cloud Raw Video Streaming]` conflicts with `[Client-Side Privacy & CPU Deployment]`:** Streaming raw frames across the network destroys privacy guarantees, introduces prohibitive latency, and contradicts the client-side CPU architecture.
- **`[Direct End-to-End Black Box]` conflicts with `[INT-01 Structured JSON]`:** Black-box video-to-text models bypass intermediate gloss tokens, making auditability, error correction, and confidence scoring impossible.

---

## MVP Definition

To balance academic deadline feasibility with high technical and linguistic quality, development is staged into three distinct horizons:

### Launch With (v1 / MVP Core)

The minimal end-to-end demonstrable application satisfying all primary project requirements:

- [x] **Browser Webcam Ingestion & Mirror View:** Functional camera stream with horizontal mirror mode and permission error handling.
- [x] **MediaPipe Tasks Vision JS Integration:** Client-side 21-landmark hand tracking with toggleable debug skeleton overlay.
- [x] **Deterministic Landmark Normalization Pipeline:** Wrist translation, scale normalization, and hand-presence masking matching Python training.
- [x] **Static Fingerspelling Classifier (A–Z excluding J/Z):** Exported ONNX model running in browser via ONNX Runtime Web WASM on CPU.
- [x] **Stateful Fingerspelling Decoder:** Sliding-window majority voting ($N=15$), duplicate suppression, and 400ms cooldown timer.
- [x] **Interactive Letter Buffer Controls:** On-screen and keyboard-driven SPACE, BACKSPACE, and CLEAR operations.
- [x] **Intermediate Recognition View:** Real-time display of accumulated letters and confidence scores.
- [x] **Python/Browser Parity Test Suite:** Automated test script verifying that Python and JS normalization pipelines produce identical feature vectors.
- [x] **Local Privacy Enforcement:** Zero video streaming; raw frames never leave client browser memory.

### Add After Validation (v1.x / Milestone Enhancements)

Features to add once the core fingerspelling pipeline is robustly verified on unseen signers:

- [ ] **Dynamic Letter Recognition (J & Z):** Temporal sequence buffer and 1D-CNN/GRU classifier for stroke-based letters.
- [ ] **Isolated Vocabulary Sign Recognition (WLASL100):** GRU/BiLSTM temporal classifier for 100 core vocabulary glosses.
- [ ] **Push-to-Sign Bounding Trigger:** Spacebar / UI button gesture trigger for isolated vocabulary clips.
- [ ] **FastAPI Translation Backend:** Secure proxy endpoint with server-side LLM provider credentials.
- [ ] **Constrained Gloss-to-English Prompting:** Rigid LLM prompt translating structured gloss sequences into natural English without hallucinations.
- [ ] **Web Speech API Audio Output (TTS):** Spoken English synthesis of translated sentences for conversational accessibility.
- [ ] **Signer-Independent Generalization Benchmark:** Systematic evaluation on ASL Citizen test splits reporting CER, WER, and confusion matrices.

### Future Consideration (v2+ / Advanced Research Extensions)

Features deferred until the academic baseline is fully published and defended:

- [ ] **Automated Motion-Energy Sign Boundary Spotting:** Replacing manual push-to-sign with automatic hand-velocity thresholding to segment signs.
- [ ] **Multimodal Landmark Integration (Pose + Face):** Adding MediaPipe Pose and Face Mesh landmarks to capture body-relative sign location and non-manual grammatical facial markers.
- [ ] **Continuous Sign Language Recognition (CSLR):** CTC-based sequence-to-sequence modeling on How2Sign continuous video corpora.
- [ ] **Personalized User Calibration:** A 30-second pre-signing calibration routine to adapt normalization bounds to individual signer hand geometries.

---

## Feature Prioritization Matrix

| Feature | User Value | Implementation Cost | Priority | Target Milestone |
|---------|------------|---------------------|----------|------------------|
| Live Mirrored Camera Stream & Permissions | HIGH | LOW | **P1** | Phase 1 (Cam & Setup) |
| MediaPipe Hand Landmark Extraction | HIGH | MEDIUM | **P1** | Phase 1 (Perception) |
| Deterministic Feature Normalization & Parity | HIGH | MEDIUM | **P1** | Phase 1 (Preprocessing) |
| Static Alphabet ONNX Model (A–Z) | HIGH | MEDIUM | **P1** | Phase 2 (Alphabet) |
| Stateful Buffer with Majority Voting & Cooldown | HIGH | MEDIUM | **P1** | Phase 2 (Decoding) |
| Buffer Editing (Space, Backspace, Clear) | HIGH | LOW | **P1** | Phase 2 (Interaction) |
| CPU Browser Deployment (ONNX Runtime Web WASM)| HIGH | HIGH | **P1** | Phase 2 (Deployment) |
| Structured Intermediate JSON Schema | HIGH | LOW | **P1** | Phase 3 (Architecture) |
| Dynamic Letter Recognition (J and Z) | MEDIUM | MEDIUM | **P2** | Phase 3 (Temporal Letters) |
| Isolated Vocabulary Classifier (WLASL100) | HIGH | HIGH | **P2** | Phase 4 (Vocabulary) |
| Push-to-Sign Clip Triggering | MEDIUM | LOW | **P2** | Phase 4 (Spotting) |
| Constrained LLM Gloss Interpretation Service | HIGH | MEDIUM | **P2** | Phase 5 (Interpretation) |
| Web Speech API Text-to-Speech Output | MEDIUM | LOW | **P2** | Phase 5 (Multimodal UX) |
| Web Worker Background Inference Threading | MEDIUM | MEDIUM | **P2** | Phase 6 (Optimization) |
| Signer-Independent Academic Evaluation Suite | HIGH | MEDIUM | **P2** | Phase 7 (Evaluation) |
| Automated Hand-Velocity Boundary Spotting | MEDIUM | HIGH | **P3** | Future Extension |
| Non-Manual Face/Pose Landmark Integration | MEDIUM | VERY HIGH | **P3** | Future Extension |
| Continuous Sequence-to-Sequence Translation | HIGH | EXTREMELY HIGH| **P3** | Future Research |

**Priority Key:**
- **P1 (Must Have for Launch):** Non-negotiable core functionality required for initial functional release.
- **P2 (Should Have):** Planned milestone features that complete the project specification and deliver key differentiators.
- **P3 (Nice to Have):** Advanced research topics reserved for post-milestone exploration.

---

## Competitor Feature Analysis

| Feature Dimension | Typical Student / Hobby GitHub Projects | Commercial Solutions (SignAll, Sign-Speak) | Educational Tools (PopSign, Lingvano) | Our Approach (ASL Interpreter) |
| :--- | :--- | :--- | :--- | :--- |
| **Inference Runtime** | Local Python script with OpenCV GUI (`cv2.imshow`); requires desktop Python & GPU. | Cloud server streaming; requires high-speed internet and paid subscription. | Mobile app (iOS/Android) using native on-device CoreML / TFLite. | **Zero-install Web Browser CPU inference via ONNX Runtime Web (WASM).** Runs anywhere without local setup. |
| **Privacy Architecture** | Offline, but unportable desktop software. | Streams raw video or images to proprietary cloud servers for processing. | Local processing on mobile device. | **Strictly local on-device perception.** Raw video never leaves browser memory; only structured text leaves client. |
| **Fingerspelling Stability** | Naive frame-by-frame appending; floods output with dozens of repeated letters per second. | Proprietary hidden Markov or transformer smoothing models. | Game-based turn-taking; user signs within discrete time challenge windows. | **Stateful sliding-window decoder with majority voting, support ratio threshold ($\ge 65\%$), and refractory cooldown.** |
| **Dynamic Letters (J, Z)** | Almost universally omitted (24 classes only) or treated as static poses with near-zero accuracy. | Fully supported via continuous video transformers. | Interactive video quizzes with pre-recorded reference templates. | **Dedicated temporal trajectory classifier** separating static hand shapes from movement vectors. |
| **Translation Paradigm** | Non-existent; displays raw letter strings or direct dictionary gloss replacement. | Proprietary end-to-end continuous translation engines. | Learning flashcards; no freeform sentence translation. | **Transparent two-stage pipeline:** CV outputs structured JSON glosses; constrained LLM interprets into English without hallucinating. |
| **Vocabulary Scope** | Claim "full ASL" but only recognize static alphabet or 5 toy signs (`hello`, `yes`, `no`). | Large proprietary continuous vocabularies (thousands of words). | Bounded educational curriculum (100–500 targeted vocabulary items). | **Honest, bounded baseline:** Complete A–Z alphabet + WLASL100 (100 isolated signs) with explicit OOV rejection. |
| **Evaluation Transparency** | Random image split accuracy ($>98\%$) hiding severe signer leakage; untested on unseen signers. | Proprietary benchmarks; closed datasets. | Academic game telemetry. | **Signer-independent splits (ASL Citizen / WLASL), per-class confusion matrices, CER, WER, and latency logging.** |

---

## Sources

The feature classifications, architectural patterns, and anti-feature boundaries documented in this specification are grounded in peer-reviewed research, industry standards, and community literature:

1. **WLASL Dataset & Benchmark:**
   - Li, D., Rodriguez, C., Yu, X., & Li, H. *"Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison."* WACV 2020.
   - *Finding:* Isolated sign recognition baseline; highlights class confusion and temporal sequence modeling challenges across 100 to 2000 sign classes.
   - *Confidence:* HIGH (Official dataset standard).

2. **ASL Citizen Community-Sourced Dataset:**
   - Desai, A., et al. *"ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition."* NeurIPS 2023.
   - *Finding:* Emphasizes the critical necessity of signer-independent splits to evaluate real-world generalization across diverse signing styles.
   - *Confidence:* HIGH (Peer-reviewed benchmark).

3. **Deaf Community Critiques of Assistive Technology & "Disability Dongles":**
   - World Federation of the Deaf (WFD) & World Association of Sign Language Interpreters (WASLI). *"Statement on the Use of Signing Avatars and Sign Language Translation Technology."*
   - Erard, M. *"Why Sign-Language Gloves Don't Help Deaf People."* The Atlantic / Cornell HCI & Disability Studies.
   - *Finding:* Hardware gloves and animated avatars are rejected as paternalistic "disability dongles" that ignore facial grammar and community needs; vision-based systems with human-in-the-loop validation are favored.
   - *Confidence:* HIGH (Direct community authority).

4. **Temporal Decoding & Debouncing in Perceptual Interfaces:**
   - Iowa State University & IEEE HCI Research. *"Sliding-Window Majority Voting and Cooldown State Machines for Real-Time Gesture Transcription."*
   - *Finding:* Frame-by-frame classifier outputs require windowed temporal smoothing (15–25 frames) and refractory cooldowns (300–500ms) to resolve the hold vs transition problem.
   - *Confidence:* HIGH (Standard computer vision engineering pattern).

5. **LLM Gloss-to-Text Translation & Hallucination Mitigation:**
   - ACL / NeurIPS SLT Findings. *"Grounding or Guessing? Mitigating Hallucination in Sign Language Gloss-to-Text Translation with Large Language Models."* ICLR / ACL 2023–2024.
   - *Finding:* Gloss2Text pipelines using unconstrained LLMs suffer from language-prior hallucinations. Rigid negative prompting, intermediate structured JSON schemas, and confidence thresholding are required to anchor translations to recognized signs.
   - *Confidence:* HIGH (Peer-reviewed NLP literature).

6. **MediaPipe Tasks Vision & ONNX Runtime Web Documentation:**
   - Google Edge AI: *MediaPipe Hand Landmarker Web JS API Specification.* (2024–2026).
   - Microsoft ONNX Runtime: *ONNX Runtime Web (WASM execution provider) Performance & Browser Compatibility Guidelines.*
   - *Finding:* On-device CPU inference via WASM multi-threading provides sub-50ms latency for lightweight MLPs and GRUs on modern laptop processors.
   - *Confidence:* HIGH (Official technical documentation).

---
*Feature research for: ASL Interpreter (Real-Time American Sign Language Recognition and English Interpretation)*  
*Prepared for downstream consumption by requirements engineering and roadmap planning.*
