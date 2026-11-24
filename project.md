# ASL Interpreter

## Project Specification, Architecture, Research Plan, and Development Roadmap

**Project type:** Academic BTech CSE / AI-ML project\
**Working title:** Real-Time American Sign Language Recognition and
English Interpretation\
**Initial deployment target:** Browser-based webcam application with CPU
inference\
**Training environment:** Local development machine with NVIDIA GPU\
**Source control:** Git + GitHub\
**Status:** Planning / pre-implementation\
**Document version:** 1.0\
**Date:** 24 November 2026

------------------------------------------------------------------------

# 1. Project overview

The ASL Interpreter is an academic machine-learning project intended to
recognize selected American Sign Language (ASL) fingerspelling and
vocabulary signs from a live webcam stream and present the recognized
content as text. A language-model API may subsequently help convert a
carefully constrained sequence of recognized ASL glosses into readable
English.

The project will be developed progressively:

1.  Static and dynamic fingerspelling recognition (A--Z).
2.  Word construction from recognized fingerspelling.
3.  Isolated vocabulary-sign recognition.
4.  A constrained gloss-to-English interpretation component.
5.  Research into continuous ASL recognition and translation.

The system is not initially intended to understand unrestricted, fluent
ASL conversation. Continuous sign-language recognition is a
substantially harder research problem involving temporal segmentation,
linguistic structure, non-manual signals, signer variation, and
contextual interpretation. The project must describe its actual
capabilities accurately.

## 1.1 Core objectives

-   Build a real-time webcam recognition pipeline.
-   Train and evaluate original recognition models using public datasets
    and, where appropriate, additional locally collected data.
-   Use hand landmarks as the primary initial visual representation.
-   Recognize static alphabet configurations and dynamic letters/signs
    through separate model paths.
-   Construct words and sign sequences without requiring a button press
    after every gesture.
-   Make inference practical on ordinary CPU-equipped computers through
    a web browser.
-   Keep model training local on the developer's NVIDIA GPU where
    practical.
-   Integrate an LLM through a backend API without exposing API
    credentials in the browser.
-   Evaluate accuracy, generalization, latency, and usability rather
    than reporting accuracy alone.
-   Maintain reproducible experiments, dataset provenance,
    documentation, and code through GitHub.

## 1.2 Non-goals for the first release

The first release will not claim to:

-   Translate every ASL sentence or unrestricted conversation.
-   Recognize every ASL sign.
-   Reliably infer meaning from facial expressions or body grammar
    before those features are implemented and evaluated.
-   Replace a qualified human interpreter.
-   Guarantee accessibility or communication suitability without testing
    with Deaf and ASL-fluent participants.
-   Translate arbitrary English directly into ASL.
-   Work equally well for every camera, lighting condition, signer, or
    signing environment.

------------------------------------------------------------------------

# 2. Important language and research considerations

ASL is a natural language with its own grammar and linguistic structure.
It is not English represented by hand gestures. ASL is also distinct
from Indian Sign Language (ISL), British Sign Language (BSL), and other
sign languages.

The project will focus specifically on ASL. Dataset labels, model
outputs, documentation, and user-interface text must consistently use
ASL terminology.

Sign meaning can depend on more than a static hand shape. Relevant
information can include:

-   Hand shape.
-   Palm and hand orientation.
-   Location relative to the body.
-   Movement and trajectory.
-   One- or two-handed articulation.
-   Facial expression and mouth movements.
-   Head and upper-body movement.
-   Timing and transitions between signs.

For this reason, hand landmarks are a practical starting representation,
not a complete representation of ASL.

The project will distinguish these tasks:

  -------------------------------------------------------------------------
  Task                      Meaning                 Planned stage
  ------------------------- ----------------------- -----------------------
  Fingerspelling            Recognize individual    Phase 1
  recognition               ASL letters             

  Fingerspelling            Combine letters into    Phase 2
  transcription             words                   

  Isolated sign recognition Classify one sign from  Phase 3
                            a bounded clip          

  Gloss sequence            Process a sequence of   Phase 4
  interpretation            recognized sign labels  

  Continuous sign           Recognize and translate Advanced research
  recognition/translation   an uninterrupted        
                            signing stream          
  -------------------------------------------------------------------------

A signed HELLO and the letters H-E-L-L-O are different inputs and must
not be treated as the same recognition problem.

------------------------------------------------------------------------

# 3. Product requirements

## 3.1 Functional requirements

### FR-01: Webcam input

-   Request camera permission through the browser.
-   Display a live camera preview.
-   Allow the user to select an available camera where browser support
    permits.
-   Handle denied permissions, unavailable cameras, and camera errors
    gracefully.
-   Provide a clear camera start/stop control.

### FR-02: Landmark extraction

-   Run hand landmark detection on live frames.
-   Initially extract up to two hands.
-   Preserve handedness and hand-presence information.
-   Expose a debug view that can draw detected landmarks and
    connections.
-   Avoid sending webcam frames to a remote service by default.

### FR-03: Alphabet recognition

-   Recognize the supported static ASL alphabet classes.
-   Handle J and Z through a temporal recognition path rather than
    pretending they are static poses.
-   Show the predicted class and confidence/score.
-   Support an unknown or uncertain state.
-   Avoid adding a character to the text buffer on every camera frame.

### FR-04: Fingerspelling buffer

-   Accumulate recognized letters into text.
-   Provide explicit SPACE, DELETE, and CLEAR operations.
-   Provide a way to pause, confirm, or correct a recognized letter.
-   Prevent repeated characters caused by a user holding one pose.
-   Display the recognized letter sequence separately from any
    translated output.

### FR-05: Isolated sign recognition

-   Recognize a defined initial vocabulary from a bounded temporal clip.
-   Include an unknown/other outcome where appropriate.
-   Show the predicted gloss and confidence.
-   Support a clear mechanism for starting and ending a sign or
    detecting a sign boundary.
-   Do not represent an isolated-sign classifier as continuous sentence
    understanding.

### FR-06: Translation

-   Send only completed, structured recognition output to the backend.
-   Keep the original recognition sequence visible.
-   Use a constrained translation prompt.
-   Do not invent missing signs or silently replace uncertain
    predictions.
-   Clearly label the English sentence as an interpretation.
-   Allow the user to review, edit, or reject the interpretation.

### FR-07: Browser deployment

-   Run camera capture, landmark extraction, and supported recognition
    models in the browser.
-   Support CPU inference as the default deployment target.
-   Avoid requiring a dedicated GPU in the user's computer.
-   Provide a performance fallback such as lower input resolution,
    reduced inference frequency, or a smaller model.
-   Do not require Python or a locally installed ML runtime for ordinary
    end users.

## 3.2 Non-functional requirements

-   **Privacy:** camera frames remain on-device by default. Only
    explicit translation requests send recognized text/glosses to the
    backend.
-   **Security:** API keys and provider credentials remain server-side.
-   **Latency:** measure end-to-end latency and report it; do not claim
    real-time performance without measurement.
-   **Reliability:** handle missing hands, low confidence, camera
    interruptions, and model loading errors.
-   **Reproducibility:** record dataset versions, splits, random seeds,
    model configurations, and evaluation results.
-   **Maintainability:** separate data processing, model training,
    inference, translation, and UI code.
-   **Accessibility:** use readable text, keyboard-accessible controls,
    clear state indicators, and avoid relying on color alone.

------------------------------------------------------------------------

# 4. Target architecture

The project will use a hybrid development and deployment architecture:

-   Training and experiments: Python, PyTorch, local NVIDIA GPU.
-   Browser inference: JavaScript/TypeScript, MediaPipe Tasks Vision,
    and a browser-compatible model runtime.
-   Backend: Python FastAPI for translation requests and any non-browser
    services.
-   Frontend: React and TypeScript.
-   Source control: GitHub.

## 4.1 High-level architecture

``` text
                    DEVELOPMENT / TRAINING
  Public datasets + permitted collected samples
                       |
                       v
              Python preprocessing
                       |
                       v
             MediaPipe landmark extraction
                       |
                       v
             Feature/sequence datasets
                       |
                       v
             PyTorch training on local GPU
                       |
                       v
            Evaluation + model selection
                       |
                       v
           Export browser-compatible model
                       |
                       v
                  GitHub releases
                       |
                       v
                 DEPLOYMENT
                       |
                       v
             Browser webcam capture
                       |
                       v
       MediaPipe Tasks Vision (JavaScript)
                       |
                       v
              Landmark normalization
                       |
             +---------+----------+
             |                    |
             v                    v
       Alphabet model       Temporal sign model
        (static/dynamic)      (isolated signs)
             |                    |
             v                    v
       Letter buffer          Sign buffer
             |                    |
             +---------+----------+
                       |
                       v
           Structured intermediate output
                       |
              User confirmation / review
                       |
                       v
             FastAPI translation endpoint
                       |
                       v
                  LLM provider API
                       |
                       v
              English interpretation
                       |
                       v
                 Browser UI / TTS
```

## 4.2 Critical browser inference decision

The trained PyTorch model will not be loaded directly into a normal
browser. PyTorch is the training framework; browser inference requires
an exported and supported format/runtime.

The preferred initial route is:

1.  Train models in PyTorch.
2.  Export compatible models to ONNX where the operators and model
    architecture permit.
3.  Run the exported model with ONNX Runtime Web using its WASM/CPU
    execution path.
4.  Run MediaPipe landmark extraction in JavaScript using MediaPipe
    Tasks Vision.
5.  Benchmark the actual exported model in target browsers.

Alternatives include TensorFlow.js or a model implemented directly in
JavaScript. The project should choose one browser inference runtime
after a small proof of concept, not build parallel deployment paths
without a reason.

**Important:** MediaPipe landmark extraction and the classifier are
separate runtime components. A Python MediaPipe pipeline does not
automatically become browser-compatible merely because the classifier is
exported to ONNX. The browser must use a compatible JavaScript landmark
detector and the same feature-normalization conventions as training.

A parity test must compare the Python and browser landmark/normalization
outputs on the same sample inputs.

## 4.3 CPU-first deployment principles

-   Use compact MLP/GRU/LSTM models initially.
-   Keep input feature dimensions small.
-   Benchmark ONNX/WASM on CPU.
-   Avoid assuming that GPU execution is available in browsers.
-   Run expensive processing in a Web Worker where appropriate so the UI
    remains responsive.
-   Use frame throttling and a bounded frame queue.
-   Avoid accumulating stale frames if inference is slower than camera
    capture.
-   Measure model loading time, landmark extraction time, classifier
    time, and total response time separately.
-   Consider quantization only after a correct baseline has been
    exported and measured.

The local developer GPU is for training and experimentation. It is not a
deployment requirement.

------------------------------------------------------------------------

# 5. Dataset strategy

Use datasets progressively. Do not download or preprocess every dataset
at the beginning.

## 5.1 Dataset A: ASL Alphabet

**Purpose:** initial fingerspelling classification.

The commonly used Kaggle ASL Alphabet dataset contains approximately
87,000 images and 29 classes: A--Z plus SPACE, DELETE, and NOTHING.

Dataset page:\
https://www.kaggle.com/datasets/grassknoted/asl-alphabet

Use: - A--Z for static alphabet experiments. - SPACE/DELETE/NOTHING only
if their dataset definitions are suitable for the interface behavior. -
Additional dynamic samples for J and Z.

Cautions: - Inspect the exact downloaded version and label
distribution. - The original test set is too small to establish robust
real-world performance. - Do not assume a random image split tests
generalization to new people. - Check for near-duplicate images and
signer/background leakage. - Preserve original images for debugging and
image-model comparisons.

## 5.2 Dataset B: WLASL

**Purpose:** isolated word-level ASL recognition.

Official repository:\
https://github.com/dxli94/WLASL

WLASL contains word-level sign videos and multiple vocabulary subsets,
commonly referred to as WLASL100, WLASL300, WLASL1000, and WLASL2000.

Initial choice: WLASL100.

Before training: - Read the dataset paper and repository instructions. -
Inspect metadata and class counts. - Check which video URLs/files are
still available. - Respect the dataset's terms and access conditions. -
Identify signer IDs and use signer-aware splits. - Check label
definitions, glosses, and any dialect/variation notes. - Record missing
or corrupt videos. - Do not assume all videos can be redistributed
through GitHub.

The dataset is for isolated signs, not uninterrupted conversational ASL.

## 5.3 Dataset C: ASL Citizen

**Purpose:** additional isolated-sign experiments and signer
generalization.

Research page:\
https://www.microsoft.com/en-us/research/project/asl-citizen/

ASL Citizen is a large community-sourced isolated-sign dataset. It is
valuable for studying real-world variation and signer-independent
evaluation.

Use it only after the WLASL pipeline works. Review its license and
research-use restrictions before downloading, redistributing, or using
it outside permitted research.

## 5.4 Dataset D: How2Sign

**Purpose:** advanced continuous ASL recognition and translation
research.

Official website:\
https://how2sign.github.io/

How2Sign contains continuous ASL videos with aligned language-related
annotations and multimodal information. It is relevant to the long-term
continuous translation objective.

It is not required for the first working application. Review its access
and usage conditions before use.

## 5.5 Dataset policy and provenance

For every dataset, create a `DATASET_CARD.md` recording:

-   Official dataset name and source URL.
-   Dataset version/date accessed.
-   License and permitted use.
-   Citation required by the dataset authors.
-   Number of classes, samples, videos, and signers.
-   Annotation format and label conventions.
-   Preprocessing performed.
-   Missing/corrupt data.
-   Train/validation/test split methodology.
-   Known biases and limitations.

Do not commit raw datasets, large video archives, or private recordings
to GitHub. Use documented download instructions, ignored local data
directories, or an approved data-hosting mechanism.

------------------------------------------------------------------------

# 6. Landmark and feature representation

## 6.1 Initial hand representation

MediaPipe Hand Landmarker returns 21 landmarks per detected hand. Each
landmark has x, y, and z coordinates.

For two hands:

`2 hands × 21 landmarks × 3 coordinates = 126 values`

However, the actual feature tensor must also preserve: - Which hand was
detected. - Handedness. - Hand-presence masks. - Any relevant
confidence/visibility information available from the detector.

Do not represent a missing hand as an ordinary valid hand with all-zero
coordinates unless the model also receives an explicit presence mask.

## 6.2 Normalization

Implement and document a deterministic normalization pipeline.

Candidate operations: 1. Convert image-relative coordinates into a
consistent coordinate representation. 2. Translate coordinates relative
to a stable hand reference such as the wrist. 3. Normalize scale using a
robust hand-size measurement. 4. Preserve hand orientation where it
carries meaning. 5. Preserve handedness and hand presence. 6. Handle
missing detections and out-of-frame hands. 7. Keep feature ordering
fixed and versioned.

Avoid aggressive rotation normalization if it removes orientation
information needed to distinguish signs.

The exact normalization method must be selected through experiments and
applied identically during training and browser inference.

## 6.3 Advanced representation

Hand landmarks alone are not sufficient for complete ASL interpretation.

For later experiments, investigate: - Pose landmarks for body-relative
signing location. - Face landmarks and non-manual features. - Relative
positions between hands, face, and upper body. - Temporal velocity and
displacement features. - Two-hand coordination.

Add these features only when there is a clear experiment and suitable
dataset annotation. Do not increase model complexity without evidence
that the added features help.

------------------------------------------------------------------------

# 7. Model plan

## 7.1 Static alphabet model

Initial input: - Normalized hand landmarks. - Hand-presence and
handedness features.

Candidate models: - Support Vector Machine. - Random Forest. -
Multi-Layer Perceptron (MLP).

Suggested MLP starting point:

``` text
Input: normalized landmark features
Dense(256) + ReLU + Dropout
Dense(128) + ReLU + Dropout
Dense(number_of_classes)
Softmax at inference
```

This is a baseline configuration, not a guaranteed optimum. Tune hidden
dimensions, dropout, learning rate, and weight decay using validation
data.

Train a raw-image baseline such as MobileNetV3 as a comparison if time
and compute allow. The image baseline is useful for evaluating the
trade-off between learned image features and manually extracted
landmarks.

## 7.2 Dynamic letters

J and Z require movement. A single-frame classifier cannot adequately
represent their articulation.

Collect or obtain labelled sequences and train a temporal classifier.
Keep dynamic-letter recognition separate from the static alphabet model
initially.

## 7.3 Isolated sign model

Input:

`T × F`

Where: - `T` is the number of sampled video frames. - `F` is the
per-frame feature dimension.

Candidate models: - GRU. - LSTM/BiLSTM. - Small Transformer Encoder.

Initial baseline: - Fixed-length sampled sequence. - One or two hands
initially. - Temporal classifier with a defined unknown/other outcome.

A fixed sequence length such as 30 or 60 frames is an experiment, not a
universal truth. Test different sequence lengths and sampling rates.

BiLSTM is appropriate for classifying a completed clip because it uses
both past and future context. It is not inherently a zero-latency
streaming model. A future streaming implementation should investigate
causal GRU/LSTM or causal Transformer approaches.

## 7.4 Continuous recognition: future research

For continuous signing, investigate: - Temporal segmentation. -
Sliding-window classification. - Motion-based boundary detection. -
Hidden Markov Models. - Connectionist Temporal Classification (CTC). -
Sequence-to-sequence Transformers. - Gloss recognition and sign-to-text
translation.

This is an advanced stage. Do not claim continuous ASL translation based
only on a classifier that predicts one isolated sign from a fixed
window.

------------------------------------------------------------------------

# 8. Recognition and sequence-management logic

The model output must not be appended to the text buffer on every frame.

Implement a stateful decoder with: - Confidence thresholds chosen on
validation data. - Temporal smoothing or prediction voting. - Minimum
stable-duration requirements. - A cooldown/refractory interval after
accepting a sign. - Explicit sign-boundary or user-confirmation logic. -
Unknown/uncertain output. - Duplicate suppression. - Manual correction
and undo.

For fingerspelling: - Accept a letter only after stable evidence. -
Prevent one held letter from being inserted repeatedly. - Support SPACE,
DELETE, and CLEAR. - Treat J and Z as temporal gestures. - Show the
current candidate before committing it where practical.

For isolated signs: - Buffer a bounded temporal sequence. - Detect or
request a complete sign segment. - Classify the completed segment. - Add
the recognized gloss to a sequence only once. - Provide a way to correct
a wrong prediction.

A simple sliding window is acceptable for the first prototype, but it
must be documented as a prototype segmentation method.

------------------------------------------------------------------------

# 9. Intermediate representation and LLM integration

## 9.1 Why an intermediate representation is required

Do not send raw webcam frames or every frame-level prediction to the
LLM.

The recognition system should first produce a structured record. This
separates visual recognition errors from language interpretation errors.

Example fingerspelling record:

``` json
{
  "mode": "fingerspelling",
  "recognized_text": "HELLO",
  "complete": true,
  "items": [
    {"label": "H", "confidence": 0.96},
    {"label": "E", "confidence": 0.94},
    {"label": "L", "confidence": 0.93},
    {"label": "L", "confidence": 0.91},
    {"label": "O", "confidence": 0.97}
  ]
}
```

Example isolated-sign record:

``` json
{
  "mode": "isolated_sign_sequence",
  "complete": true,
  "items": [
    {"gloss": "I", "confidence": 0.97},
    {"gloss": "WANT", "confidence": 0.93},
    {"gloss": "EAT", "confidence": 0.91}
  ]
}
```

These are illustrative payloads. The actual schema should be versioned
and validated.

## 9.2 LLM responsibilities

The LLM may: - Convert a limited, recognized gloss sequence into
readable English. - Preserve the supplied meaning. - Explain
ambiguity. - Ask for clarification when necessary.

The LLM must not: - Invent signs that the CV model did not recognize. -
Silently convert low-confidence predictions into certain words. - Claim
to recover facial or grammatical information that was not captured. - Be
treated as the sign-recognition model itself.

For the initial academic prototype, describe the component as
**LLM-assisted gloss interpretation**, not full ASL translation.

## 9.3 Backend security

-   Browser sends structured text/gloss data to the backend.
-   Backend validates the payload and applies size/rate limits.
-   Backend calls the chosen LLM provider.
-   API key is stored in an environment variable or secret manager.
-   Never put provider keys in frontend source, browser storage, or
    committed files.
-   Do not send webcam frames to the LLM.
-   Avoid logging sensitive user content by default.
-   Provide a clear indication when an external API is being used.

Keep the provider integration behind an interface so the provider can be
changed without modifying the CV pipeline.

## 9.4 Translation evaluation

A fluent output is not necessarily a correct translation.

Evaluate: - Semantic preservation. - Unsupported additions. - Omitted
recognized content. - Handling of ambiguity. - Human ratings from
ASL-fluent evaluators where available.

BLEU or chrF may be included as supplementary text metrics where
reference translations exist, but they should not be the sole quality
measure.

------------------------------------------------------------------------

# 10. Browser application architecture

## 10.1 Frontend

Recommended: - React. - TypeScript. - Browser MediaDevices API for
camera access. - MediaPipe Tasks Vision JavaScript package for landmark
extraction. - ONNX Runtime Web with WASM/CPU execution for exported
models, subject to compatibility tests. - Web Workers for inference if
necessary.

Core interface: - Camera preview. - Landmark overlay toggle. -
Recognition mode selector. - Current prediction and confidence. -
Fingerspelling text buffer. - Recognized gloss sequence. - Translation
output. - Confirm, undo, clear, and speak controls. - Model loading and
camera status. - Privacy/API-use indicator.

## 10.2 Backend

Recommended: - Python. - FastAPI. - HTTP client for the chosen LLM
API. - Environment-based configuration. - Pydantic request/response
validation.

The backend should not perform routine webcam inference in the initial
architecture. That work belongs in the browser so the application can
operate on CPU-only machines without streaming camera video to a server.

## 10.3 Browser compatibility

Test at minimum on current versions of: - Chromium-based browser. -
Firefox, subject to MediaPipe and runtime compatibility. - A second
computer with CPU-only inference.

Document any browser limitations. Do not claim universal browser
compatibility until it has been tested.

------------------------------------------------------------------------

# 11. Repository structure

Suggested repository:

``` text
asl-interpreter/
│
├── README.md
├── PROJECT.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
│
├── docs/
│   ├── architecture.md
│   ├── dataset_cards/
│   ├── experiment_log.md
│   ├── evaluation_protocol.md
│   └── privacy_and_ethics.md
│
├── data/
│   ├── raw/                 # ignored by Git
│   ├── interim/             # ignored by Git
│   ├── processed/           # large artifacts ignored or externally stored
│   └── README.md
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_landmark_visualization.ipynb
│   └── 03_error_analysis.ipynb
│
├── src/
│   └── asl/
│       ├── preprocessing/
│       ├── features/
│       ├── datasets/
│       ├── models/
│       ├── training/
│       ├── evaluation/
│       ├── inference/
│       ├── decoding/
│       └── translation/
│
├── scripts/
│   ├── inspect_dataset.py
│   ├── extract_landmarks.py
│   ├── build_splits.py
│   ├── train_alphabet.py
│   ├── train_signs.py
│   ├── evaluate_model.py
│   └── export_onnx.py
│
├── models/
│   └── README.md            # trained weights not necessarily committed
│
├── backend/
│   ├── app/
│   ├── tests/
│   └── .env.example
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── tests/
│   ├── test_normalization.py
│   ├── test_dataset.py
│   ├── test_decoder.py
│   └── test_model_export.py
│
└── experiments/
    └── README.md
```

The structure may be simplified during the first phase. Avoid creating
empty modules just to match the diagram.

## 11.1 Git hygiene

The `.gitignore` must exclude: - Virtual environments. - Python cache
files. - Raw datasets and downloaded videos. - Large generated feature
arrays unless deliberately versioned. - Model checkpoints unless
deliberately released. - `.env` and API credentials. - Local logs and
temporary files. - Build outputs and `node_modules`.

Use Git LFS or a dedicated artifact/dataset hosting solution only when
needed. Do not commit large datasets to an ordinary Git repository.

------------------------------------------------------------------------

# 12. Development roadmap and milestones

The schedule below assumes approximately 12--14 weeks of focused work.
It is a planning estimate, not a guarantee.

## Phase 0 --- Research and project setup

**Estimated duration:** 1 week

Tasks: - Read the WLASL, ASL Citizen, and How2Sign papers. - Review
dataset licenses and citation requirements. - Create the GitHub
repository. - Create Python virtual environment. - Establish code
formatting and dependency management. - Create dataset cards and
experiment log. - Test webcam access and MediaPipe installation.

Deliverables: - Repository initialized. - Research notes. - Dataset
access plan. - Environment setup documented.

Exit criteria: - A clean environment can install dependencies. - Webcam
frames can be captured. - MediaPipe can detect and visualize a hand.

## Phase 1 --- Alphabet dataset and landmark pipeline

**Estimated duration:** 1--2 weeks

Tasks: - Download and inspect ASL Alphabet. - Inspect class distribution
and image quality. - Run MediaPipe on sample images. - Visualize
landmarks and extraction failures. - Implement deterministic
normalization. - Save feature arrays and metadata. - Build reproducible
splits. - Preserve source image paths and extraction status.

Deliverables: - Dataset inspection report. - Landmark extraction
script. - Feature dataset. - Visual quality-control samples.

Exit criteria: - Extraction is repeatable. - Feature dimensions and
ordering are documented. - Failed detections are measured and not
silently discarded. - Train/validation/test split is reproducible.

## Phase 2 --- Static alphabet model and webcam demo

**Estimated duration:** 2 weeks

Tasks: - Train SVM/Random Forest baseline. - Train MLP. - Compare models
on the same split. - Build confusion matrix and per-class metrics. -
Investigate common confusions. - Implement live browser or Python webcam
inference prototype. - Add smoothing and unknown state. - Collect a
small independent webcam test set.

Deliverables: - Trained baseline model. - Evaluation report. - Live
alphabet demo.

Exit criteria: - Model inference works on unseen webcam samples. - The
system does not append a letter on every frame. - Performance is
measured on data not used in training. - Known limitations are
documented.

## Phase 3 --- Fingerspelling transcription

**Estimated duration:** 1--2 weeks

Tasks: - Collect or obtain dynamic J and Z sequences. - Train a temporal
classifier for dynamic letters. - Implement letter acceptance logic. -
Add SPACE, DELETE, CLEAR, and undo. - Add user
confirmation/correction. - Test held poses and rapid transitions.

Deliverables: - Fingerspelling word buffer. - Dynamic-letter recognition
prototype. - User interaction tests.

Exit criteria: - A user can spell a word without repeated-character
flooding. - Dynamic letters have a dedicated recognition path. -
Recognition errors can be corrected.

## Phase 4 --- Isolated vocabulary recognition

**Estimated duration:** 2--3 weeks

Tasks: - Download and audit WLASL100. - Inspect available videos and
signer metadata. - Build a reproducible video-to-landmark pipeline. -
Define temporal sampling and padding/masking. - Train GRU/LSTM
baseline. - Compare temporal sequence lengths. - Evaluate on
signer-independent data where possible. - Add unknown/low-confidence
behavior. - Implement bounded sequence inference.

Deliverables: - WLASL100 processed metadata/features. - Trained temporal
model. - Evaluation report. - Isolated-sign webcam prototype.

Exit criteria: - Data split avoids signer leakage. - Model evaluation is
reproducible. - Runtime inference works on a completed sign segment. -
Unknown/uncertain predictions are handled.

## Phase 5 --- Intermediate representation and LLM integration

**Estimated duration:** 1 week

Tasks: - Define and version structured recognition schema. - Separate
fingerspelling output from isolated-sign gloss output. - Implement
backend translation endpoint. - Integrate selected LLM provider. - Add
constrained prompt and output validation. - Handle API failures, rate
limits, timeouts, and invalid output. - Preserve original recognized
sequence. - Add user review/correction.

Deliverables: - FastAPI translation service. - LLM-assisted
interpretation. - Error and uncertainty handling.

Exit criteria: - No API key exists in frontend code. - No webcam frame
is sent to the LLM. - Translation is only requested for completed,
reviewed input. - Original recognition output remains visible.

## Phase 6 --- Browser CPU deployment

**Estimated duration:** 1--2 weeks

Tasks: - Export selected model to ONNX or another supported browser
format. - Verify numerical parity against Python inference. - Integrate
MediaPipe Tasks Vision in JavaScript. - Integrate ONNX Runtime Web/WASM
or chosen runtime. - Implement worker-based inference if necessary. -
Measure CPU latency and memory. - Test a second CPU-only computer. - Add
performance fallback controls.

Deliverables: - Browser-based webcam application. - CPU inference. -
Deployment documentation.

Exit criteria: - No Python installation is required by the end user. -
Camera and inference run locally in the browser. - Model output matches
the Python reference within defined tolerance. - Performance is measured
on CPU hardware.

## Phase 7 --- Final evaluation, report, and presentation

**Estimated duration:** 1--2 weeks

Tasks: - Run final reproducible experiments. - Prepare per-class metrics
and confusion matrices. - Evaluate unseen signers. - Measure latency,
FPS, and model size. - Run usability tests with informed participants. -
Document dataset limitations and ethical considerations. - Prepare
report, diagrams, demo, and presentation.

Deliverables: - Final application. - Reproducible experiment
artifacts. - Academic report. - Demonstration video. - GitHub
documentation.

## Advanced research extension

Only after the above milestones: - Investigate How2Sign. - Add pose and
face features. - Investigate continuous temporal segmentation. -
Experiment with CTC or sequence-to-sequence architectures. - Evaluate
continuous sign-to-English translation with appropriate references and
ASL-fluent reviewers.

------------------------------------------------------------------------

# 13. Evaluation protocol

## 13.1 Classification metrics

For alphabet and isolated-sign classification, report: - Accuracy. -
Macro precision. - Macro recall. - Macro F1. - Per-class
precision/recall/F1. - Confusion matrix. - Number of samples per class.

Macro-F1 is important when classes are imbalanced.

## 13.2 Signer generalization

The evaluation must distinguish between: - Samples from signers seen
during training. - Samples from signers not seen during training.

Prefer official signer-independent splits where available. Otherwise,
construct and document a signer-disjoint split.

Do not randomly split adjacent frames or clips from the same recording
across train and test.

For image datasets without signer IDs, explicitly acknowledge that
signer-independent evaluation may not be possible. Collect a separate
test set from additional participants where consent and permissions
allow.

## 13.3 Sequence metrics

For transcription/sequence tasks, report: - Character Error Rate (CER)
for fingerspelling. - Word Error Rate (WER) for word sequences. -
Sequence exact-match rate where meaningful.

## 13.4 Runtime metrics

Measure: - Camera capture rate. - Landmark extraction latency. - Model
inference latency. - Total frame-to-prediction latency. - End-to-end
utterance latency. - FPS. - Browser memory use. - Model download/load
time. - Model file size.

Report the hardware, browser, input resolution, model version, and
runtime configuration used for each benchmark.

## 13.5 Translation evaluation

Evaluate: - Semantic preservation. - Unsupported additions. - Missing
recognized content. - Ambiguity handling. - Human ratings from
ASL-fluent evaluators where possible.

BLEU/chrF can be supplementary metrics where reference translations
exist. They do not establish that the translation is linguistically
correct.

------------------------------------------------------------------------

# 14. Experiment tracking and reproducibility

Every experiment should record:

-   Experiment ID.
-   Date.
-   Dataset version.
-   Dataset split identifier.
-   Random seed.
-   Feature schema/version.
-   Model architecture.
-   Hyperparameters.
-   Training duration.
-   Hardware and software versions.
-   Validation metrics.
-   Test metrics.
-   Checkpoint path/hash.
-   Notes about errors and limitations.

Use a simple CSV/Markdown log initially. Add MLflow or another
experiment tracker only if it becomes useful.

Never tune model hyperparameters against the final test set.

------------------------------------------------------------------------

# 15. Privacy, consent, and responsible development

This project processes video of people signing. Treat recordings as
sensitive personal data even when they are not legally classified as a
special category in a particular jurisdiction.

Requirements: - Obtain informed consent before collecting or using
participant recordings. - Explain the purpose, storage, access,
retention, and deletion process. - Do not collect identifiable video
unless necessary. - Prefer extracting landmarks locally and deleting
source video when appropriate. - Do not upload participant recordings to
public repositories. - Do not use dataset content beyond its license. -
Avoid recording bystanders. - Provide a clear camera stop control. - Do
not send camera frames to an external LLM. - Make external API use
transparent. - Do not present the application as a substitute for a
qualified interpreter. - Seek feedback from Deaf and ASL-fluent
people. - Document demographic and signer coverage limitations.

The project should not claim to represent or serve the entire Deaf
community based on a limited dataset.

------------------------------------------------------------------------

# 16. Risks and mitigation

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  Hand detector misses a hand         Track extraction failures, improve
                                      camera framing, handle missing data

  Similar-looking signs are confused  Inspect confusion matrix, add
                                      relevant features, collect targeted
                                      data

  Static model fails on J/Z           Dedicated temporal classifier

  Model learns background or signer   Landmark baseline, augmentation,
  identity                            signer-independent evaluation

  Continuous signs are segmented      Start with isolated signs; develop
  incorrectly                         segmentation as a separate research
                                      task

  LLM invents missing content         Constrained prompt, structured
                                      input, output validation, user
                                      confirmation

  Browser CPU inference is slow       Smaller model, WASM benchmark,
                                      workers, frame throttling,
                                      quantization

  Python/browser predictions differ   Shared feature schema and parity
                                      tests

  Dataset links or videos are         Audit availability early and
  unavailable                         document missing samples

  Dataset license restricts use       Review terms before downloading,
                                      redistributing, or publishing

  API outage or rate limits           Clear fallback, retry policy,
                                      timeout, no silent translation
                                      failure

  Inadequate signer diversity         Recruit additional consenting
                                      testers and report limitations
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 17. Initial technical stack

  -----------------------------------------------------------------------
  Area                                Technology
  ----------------------------------- -----------------------------------
  Main development language           Python

  Training                            PyTorch

  Computer vision                     OpenCV

  Landmark extraction during training MediaPipe Tasks

  Browser landmark extraction         MediaPipe Tasks Vision JavaScript

  Browser model runtime               ONNX Runtime Web (WASM/CPU),
                                      subject to proof of concept

  Data processing                     NumPy, Pandas

  Classical ML baselines              scikit-learn

  Evaluation/plots                    scikit-learn, Matplotlib

  Frontend                            React + TypeScript

  Backend                             FastAPI

  LLM integration                     Provider API through backend

  Version control                     Git + GitHub

  Testing                             pytest + frontend test tooling
  -----------------------------------------------------------------------

Use pinned, compatible dependency versions once the environment is
verified. Do not blindly install the newest version of every package
into a single environment.

------------------------------------------------------------------------

# 18. Initial development environment

The developer machine is a Linux laptop with an NVIDIA GPU and 16 GB
system RAM. Confirm the exact GPU model, driver, CUDA compatibility, and
available VRAM before choosing PyTorch installation commands.

Suggested setup:

``` bash
mkdir asl-interpreter
cd asl-interpreter

git init
python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

Install the appropriate PyTorch build by following the official PyTorch
installation selector for the installed OS and GPU driver.

Then install the initial project dependencies:

``` bash
pip install opencv-python mediapipe
pip install numpy pandas scikit-learn
pip install matplotlib tqdm jupyter
pip install pytest
```

Verify: - Python version. - PyTorch version. -
`torch.cuda.is_available()`. - GPU name and available memory. -
MediaPipe import and hand detection. - OpenCV camera access.

Do not assume that a CUDA-enabled PyTorch installation means MediaPipe
itself will use the NVIDIA GPU. Benchmark each component separately.

For the browser: - Install a current Node.js LTS release. - Create the
React + TypeScript frontend. - Test MediaPipe Tasks Vision in the target
browser. - Test ONNX Runtime Web WASM CPU inference with a tiny sample
model before exporting the full classifier.

------------------------------------------------------------------------

# 19. GitHub workflow

Recommended initial branch strategy: - `main`: stable, documented
state. - `dev`: integration branch if the project becomes large
enough. - Feature branches for meaningful work,
e.g. `feature/landmark-extraction`.

Commit examples: - `chore: initialize project structure` -
`docs: add dataset cards and research plan` -
`feat: add hand landmark extraction` -
`feat: add landmark normalization` -
`feat: train alphabet MLP baseline` -
`test: add Python-browser feature parity tests`

Every significant experiment should be reproducible from documented
commands and configuration files.

Do not commit: - API keys. - `.env` files. - Raw datasets without
permission. - Private participant videos. - Large checkpoints without a
deliberate release/artifact strategy.

------------------------------------------------------------------------

# 20. Definition of done

The project can be considered a successful first academic release when:

1.  A browser can access a webcam with user permission.
2.  MediaPipe extracts hand landmarks in the browser.
3.  The browser runs the trained alphabet model on CPU.
4.  The system recognizes the supported static alphabet classes and
    handles dynamic letters through a separate temporal method or
    clearly documents them as unsupported.
5.  Fingerspelling can be accumulated into editable text.
6.  A trained temporal model recognizes a defined isolated-sign
    vocabulary.
7.  Uncertain predictions are not silently treated as correct.
8.  Completed recognized sequences can be sent to a backend for
    constrained LLM-assisted interpretation.
9.  API credentials are never exposed to the browser.
10. Evaluation includes per-class metrics and unseen-signer testing
    where data permits.
11. CPU inference latency and model size are documented.
12. Dataset provenance, licensing, limitations, and citations are
    documented.
13. The GitHub repository contains reproducible instructions and no
    unauthorized dataset content or secrets.

------------------------------------------------------------------------

# 21. Immediate next steps --- do not skip the research/setup gate

Before training any model:

1.  Create the GitHub repository.
2.  Add this project specification as `PROJECT.md`.
3.  Read the WLASL paper and repository instructions.
4.  Verify access to the ASL Alphabet dataset and its current
    license/terms.
5.  Confirm the local GPU and software environment.
6.  Create a minimal Python environment.
7.  Test OpenCV webcam capture.
8.  Test MediaPipe landmark extraction on a few images and live webcam
    frames.
9.  Prototype browser-side MediaPipe + ONNX Runtime Web/WASM CPU
    inference using a tiny dummy model.
10. Only then commit to the full training and deployment pipeline.

The browser proof of concept is important: it validates the requirement
that the final application runs on CPU in a browser before substantial
time is spent training models.

------------------------------------------------------------------------

# 22. Reference resources

## Datasets

-   ASL Alphabet:
    https://www.kaggle.com/datasets/grassknoted/asl-alphabet
-   WLASL: https://github.com/dxli94/WLASL
-   ASL Citizen:
    https://www.microsoft.com/en-us/research/project/asl-citizen/
-   How2Sign: https://how2sign.github.io/

## Frameworks and documentation

-   MediaPipe Hand Landmarker:
    https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
-   MediaPipe Tasks Vision:
    https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js
-   PyTorch: https://pytorch.org/docs/stable/
-   ONNX: https://onnx.ai/
-   ONNX Runtime Web:
    https://onnxruntime.ai/docs/get-started/with-javascript/web.html
-   FastAPI: https://fastapi.tiangolo.com/
-   React: https://react.dev/
-   Hugging Face Transformers: https://huggingface.co/docs/transformers/

## Research papers

-   WLASL --- Word-level Deep Sign Language Recognition from Video: A
    New Large-scale Dataset and Methods Comparison.
-   ASL Citizen --- A Community-Sourced Dataset for Advancing Isolated
    Sign Language Recognition.
-   How2Sign --- A Large-scale Multimodal Dataset for Continuous
    American Sign Language.

Always consult the original papers and dataset documentation for exact
dataset statistics, splits, citations, and license terms before using
them in the final academic report.

------------------------------------------------------------------------

# 23. Final project direction

The project's central engineering contribution is not simply detecting
hand shapes. It is building a reproducible pipeline that connects:

**Webcam perception → landmark representation → temporal/static
recognition → sequence management → constrained language interpretation
→ CPU browser deployment.**

The project should prioritize a reliable, honestly evaluated
fingerspelling and isolated-sign system first. Continuous ASL
translation remains a clearly identified advanced research extension
until the data, model, and evaluation methodology support that claim.
