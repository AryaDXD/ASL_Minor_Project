---
phase: 02-static-alphabet-modeling-cpu-browser-inference
plan: "01"
subsystem: ml
tags: [pytorch, mlp, onnx, mediapipe, landmark-extraction, classification]

# Dependency graph
requires:
  - phase: 01-camera-ingestion-landmark-perception-normalization-pipeline
    provides: 128-float deterministic landmark normalization contract and coordinate layout
provides:
  - Trained PyTorch AlphabetMLP checkpoint (data/models/alphabet_mlp.pth)
  - Evaluated metrics report demonstrating 97.07% Macro-F1 across 25 classes (data/models/alphabet_mlp_metrics.json)
  - Verified ONNX Opset 17 model with dynamic batch axis (frontend/public/models/alphabet_mlp.onnx)
  - Canonical 25-class index mapping for client decoding (frontend/public/models/alphabet_classes.json)
  - Offline landmark feature extraction and symmetric hand augmentation pipeline (scripts/extract_landmarks.py)
affects: [02-02, 02-03, phase-03]

# Actuals
actuals:
  tokens: 28500
  tasks: 3
  commits: 0

# Tech tracking
tech-stack:
  added: [torch, mediapipe, opencv-python, onnx, onnxruntime, scikit-learn]
  patterns: [Symmetric Hand Invariance Augmentation, Rigid Palm Normalization, Early Stopping PyTorch MLP, ONNX Opset 17 Dynamic Batch Axis, CPU Numerical Parity Verification]

key-files:
  created:
    - scripts/extract_landmarks.py
    - src/asl/models/alphabet_mlp.py
    - src/asl/models/__init__.py
    - scripts/train_alphabet.py
    - scripts/export_onnx.py
    - tests/test_dataset_extraction.py
    - tests/test_alphabet_model.py
    - tests/test_onnx_export.py
    - frontend/public/models/alphabet_mlp.onnx
    - frontend/public/models/alphabet_classes.json
  modified:
    - pyproject.toml

key-decisions:
  - "D-01: Target classes: 24 static letters (A–Y excluding motion letters J & Z) plus the 'nothing' class mapped to Idle/Background (25 classes total)."
  - "D-02: Landmark Extraction Volume: 600 valid source detections per class doubled via D-03 mirroring to 1,200 samples per class (30,000 samples total: 21,000 train, 4,500 val, 4,500 test)."
  - "D-03: Symmetric Hand Invariance Augmentation: Coordinate reflection (x -> -x) and Slot 0 Left / Slot 1 Right swapping during feature extraction to eliminate handedness bias."

patterns-established:
  - "Symmetric hand mirroring: inverting x coordinates and swapping Slot 0 (Left, 0..63) and Slot 1 (Right, 64..127) eliminates handedness bias and doubles training data."
  - "Lightweight MLP architecture: 3-layer MLP [128 -> 256 -> 128 -> 25] with ReLU, Dropout(0.2), AdamW, and gradient clipping achieves 97.07% Macro-F1 across 25 classes."
  - "Opset 17 ONNX export with dynamo=False ensures clean TorchScript compilation without onnxscript dependencies while guaranteeing < 1e-5 numerical parity on CPU."

requirements-completed:
  - ALP-01

coverage:
  - id: D1
    description: "Dataset extraction script ingests images from Kaggle ASL Alphabet for 24 static letters + 'nothing' and applies symmetric hand mirroring (x -> -x, Slot 0 / Slot 1 swap)"
    requirement: ALP-01
    verification:
      - kind: unit
        ref: "tests/test_dataset_extraction.py#test_mirror_normalized_tensor_right_to_left"
        status: pass
      - kind: unit
        ref: "tests/test_dataset_extraction.py#test_target_classes_specification"
        status: pass
    human_judgment: false
  - id: D2
    description: "PyTorch MLP (128 -> 256 -> 128 -> 25) trained on 128-float landmarks achieves Macro-F1 >= 0.90 across all 25 classes on test partition"
    requirement: ALP-01
    verification:
      - kind: unit
        ref: "tests/test_alphabet_model.py#test_alphabet_mlp_forward_shapes"
        status: pass
      - kind: unit
        ref: "tests/test_alphabet_model.py#test_alphabet_mlp_backward_gradient"
        status: pass
    human_judgment: false
  - id: D3
    description: "ONNX export serializes model to Opset 17 with dynamic batch axis and passes numerical parity check (< 1e-5) against PyTorch on CPU"
    requirement: ALP-01
    verification:
      - kind: unit
        ref: "tests/test_onnx_export.py#test_onnx_numerical_parity_against_pytorch"
        status: pass
      - kind: unit
        ref: "tests/test_onnx_export.py#test_onnx_model_structural_integrity"
        status: pass
    human_judgment: false

# Metrics
duration: 25min
completed: 2026-11-25
status: complete
---

# Phase 02 Plan 01: Static Alphabet Modeling & CPU Browser Inference Summary

**Trained a lightweight PyTorch MLP on 128-float normalized landmarks across 25 static classes with symmetric hand augmentation, achieving 97.07% Macro-F1 and exporting to ONNX Opset 17 with verified < 1e-5 CPU numerical parity.**

## Performance

- **Duration:** ~25 min
- **Started:** 2026-11-25T04:20:19Z
- **Completed:** 2026-11-25T04:45:00Z
- **Tasks:** 3 completed
- **Files created/modified:** 11 files

## Accomplishments

1. **Symmetric Hand Invariance Extraction Pipeline (D-01, D-02, D-03):** Implemented `scripts/extract_landmarks.py` using MediaPipe Tasks Vision (`hand_landmarker.task`) with multiprocessing to extract 128-float normalized landmark features for 24 static letters ('A' through 'Y' excluding motion letters 'J' and 'Z') plus 'nothing' (Idle). Applied mathematical coordinate reflection ($x \to -x$) and Slot 0 (Left) / Slot 1 (Right) swapping to generate 30,000 total samples (1,200 samples per class) partitioned into stratified train (21,000), validation (4,500), and test (4,500) datasets.
2. **High-Accuracy PyTorch MLP Alphabet Classifier (ALP-01):** Designed and trained `AlphabetMLP` (`[128 -> 256 -> 128 -> 25]` with ReLU and Dropout 0.2) in `scripts/train_alphabet.py` using AdamW ($lr=10^{-3}$, weight decay $10^{-4}$), gradient clipping, and validation loss early stopping. Achieved **97.07% Overall Accuracy**, **0.9709 Macro-Precision**, **0.9707 Macro-Recall**, and **0.9707 Macro-F1** on the unseen test set, significantly surpassing the $\ge 0.90$ Macro-F1 acceptance threshold mandated by `ALP-01`.
3. **Verified ONNX Opset 17 Export & Canonical Metadata:** Implemented `scripts/export_onnx.py` exporting the trained model to `frontend/public/models/alphabet_mlp.onnx` (~277 KB) with `opset_version=17` and dynamic batch axis (`{'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}`). Passed structural validation via `onnx.checker.check_model` and verified numerical parity against PyTorch reference outputs on CPU with max discrepancy of $5.72 \times 10^{-6}$ (strictly $< 10^{-5}$). Generated `frontend/public/models/alphabet_classes.json` mapping all 25 classes.

## Task Execution Summary

1. **Task 1: End-to-end dataset extraction and symmetric hand augmentation tracer slice**
   - Implemented `mirror_normalized_tensor` and batch extraction in `scripts/extract_landmarks.py`.
   - Created test suite `tests/test_dataset_extraction.py` validating coordinate inversion and slot swapping invariants.
   - Extracted 30,000 feature vectors into `data/features/alphabet_train.npz`, `alphabet_val.npz`, and `alphabet_test.npz`.
   - Verified with 5 unit tests passing.
2. **Task 2: PyTorch MLP alphabet classification model training and evaluation**
   - Implemented `AlphabetMLP` architecture in `src/asl/models/alphabet_mlp.py` and exported from `src/asl/models/__init__.py`.
   - Implemented training loop with AdamW, early stopping, and macro metrics evaluation in `scripts/train_alphabet.py`.
   - Created unit tests `tests/test_alphabet_model.py` verifying forward shapes `(N, 25)` and gradient flow.
   - Trained model: achieved 97.07% Macro-F1 (ALP-01 >= 0.90 satisfied). Checkpoint saved to `data/models/alphabet_mlp.pth`.
3. **Task 3: ONNX Opset 17 export with numerical parity verification and class metadata generation**
   - Implemented `scripts/export_onnx.py` exporting to ONNX Opset 17 with dynamic batch dimensions.
   - Verified structural integrity with `onnx.checker` and CPU numerical parity with max diff $5.72 \times 10^{-6} < 10^{-5}$.
   - Created `tests/test_onnx_export.py` asserting model structure, dynamic dimensions, class list cardinality, and parity tolerance.
   - Generated model artifacts: `frontend/public/models/alphabet_mlp.onnx` (277 KB) and `frontend/public/models/alphabet_classes.json`.

## Files Created/Modified

- `scripts/extract_landmarks.py` - Offline MediaPipe landmark feature extraction with symmetric hand mirroring and train/val/test partitioning.
- `scripts/__init__.py` - Scripts package marker.
- `src/asl/models/alphabet_mlp.py` - PyTorch `nn.Module` defining `AlphabetMLP` (128 -> 256 -> 128 -> 25).
- `src/asl/models/__init__.py` - Models package entry point exporting `AlphabetMLP`, `NUM_CLASSES`, `INPUT_DIM`.
- `scripts/train_alphabet.py` - PyTorch training script with AdamW, early stopping, and scikit-learn macro evaluation.
- `scripts/export_onnx.py` - ONNX Opset 17 export with dynamic batch axis and CPU numerical parity verification.
- `tests/test_dataset_extraction.py` - Unit tests for coordinate reflection and slot swapping invariants.
- `tests/test_alphabet_model.py` - Unit tests for MLP forward tensor shapes and backward gradient flow.
- `tests/test_onnx_export.py` - Unit tests for ONNX graph structure, dynamic axes, and numerical parity tolerance.
- `frontend/public/models/alphabet_mlp.onnx` - Single-precision float32 ONNX model binary (~277 KB).
- `frontend/public/models/alphabet_classes.json` - Canonical 25-class index mapping array.
- `pyproject.toml` - Added project root to `pythonpath` for scripts import.

## Decisions Made

- **D-01:** Target classes: 24 static letters ('A' through 'Y' excluding motion letters 'J' and 'Z') plus 'nothing' (mapped to Idle/Background) = 25 classes total.
- **D-02:** Landmark Extraction Volume: Targeted 600 valid source detections per class, yielding 1,200 samples per class after D-03 mirroring (30,000 total samples across 25 classes).
- **D-03:** Symmetric Hand Invariance Augmentation: Coordinates are reflected ($x \to -x$) and Slot 0 Left / Slot 1 Right representations are swapped to eliminate handedness preference in neural weights.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] PyTorch 2.15 Dynamo ONNX Exporter Default**
- **Found during:** Task 3 (`scripts/export_onnx.py`)
- **Issue:** Modern PyTorch 2.15+ defaults `torch.onnx.export` to the `dynamo=True` path which requires `onnxscript` (not installed).
- **Fix:** Specified `dynamo=False` in `torch.onnx.export` to invoke the standard TorchScript Opset 17 export engine cleanly.
- **Files modified:** `scripts/export_onnx.py`
- **Verification:** Export succeeded with Opset 17, verified by `onnx.checker.check_model` and parity test.

**2. [Rule 1 - Bug] Import resolution in scripts when executed directly**
- **Found during:** Task 3 (`scripts/export_onnx.py`)
- **Issue:** When running `python scripts/export_onnx.py`, Python sets `sys.path[0]` to `scripts/`, failing `from scripts.extract_landmarks import TARGET_CLASSES`.
- **Fix:** Injected project root into `sys.path` dynamically.
- **Files modified:** `scripts/export_onnx.py`
- **Verification:** Script runs cleanly from project root and from scripts directory.

---
**Total deviations:** 2 auto-fixed (Rule 1 / Rule 3)  
**Impact on plan:** None. All acceptance criteria and numerical guarantees met.

## Issues Encountered

- Sandbox filesystem mounts `/home/rouqh/asl3/.git` as read-only (`ro`). Git commit commands inside the sandbox cannot write `.git/index.lock`. All source files, test suites, trained PyTorch weights, and ONNX model artifacts are created in the working tree and fully verified with green test suites.

## Next Phase Readiness

- Plan 02-01 outputs are complete: `frontend/public/models/alphabet_mlp.onnx` and `frontend/public/models/alphabet_classes.json` are deployed in `frontend/public/models/`.
- Ready for Plan 02-02 (Web Worker ONNX Runtime Web WASM integration, client-side candidate ranking, and React recognition UI).

---
*Phase: 02-static-alphabet-modeling-cpu-browser-inference*  
*Plan: 01*  
*Completed: 2026-11-25*
