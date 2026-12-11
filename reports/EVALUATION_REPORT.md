# ASL Interpreter — Academic Evaluation Report

**Generated:** `2026-12-11T16:32:04Z`
**Evaluation Scope:** Single-threaded CPU ONNX Runtime (`intra_op_num_threads=1`) & Browser-equivalent WASM SIMD (`numThreads=1`), raw CV/decoder outputs only (no LLM post-correction).

## 1. Model Accuracy & PyTorch–ONNX Parity (`EVAL-01`)

| Model | Samples | Classes | Macro-Precision | Macro-Recall | Macro-F1 | Accuracy | Max Logit Diff | Top-1 Agreement | Confusion Matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `alphabet_mlp` | 4500 | 25 | 0.9659 | 0.9651 | 0.9652 | 0.9651 | 1.91e-05 | 1.0000 | `reports/figures/alphabet_confusion_matrix.png` |
| `dynamic_jz` | 2024 | 3 | 0.9939 | 0.9942 | 0.9940 | 0.9941 | 3.81e-06 | 1.0000 | `reports/figures/dynamic_jz_confusion_matrix.png` |
| `wlasl100_classifier` | 156 | 100 | 0.4198 | 0.4187 | 0.3666 | 0.4295 | 4.77e-06 | 1.0000 | `reports/figures/wlasl100_confusion_matrix.png` |

## 2. Classical ML Baselines vs. `AlphabetMLP` (`EVAL-01`)

| Model / Estimator | Macro-Precision | Macro-Recall | Macro-F1 | Accuracy | Fit Time (s) | Predict Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| LinearSVC (C=1.0) | 0.9272 | 0.9249 | 0.9252 | 0.9249 | 4.56 | 0.0057 |
| RandomForestClassifier (100 trees) | 0.9595 | 0.9589 | 0.9589 | 0.9589 | 10.97 | 0.0525 |
| **`AlphabetMLP` (ONNX CPU)** | **0.9659** | **0.9651** | **0.9652** | **0.9651** | — | — |

## 3. WLASL100 Top-15 Confused Class Pairs (`EVAL-01`)

| Rank | True Gloss | Predicted Gloss | Count |
|---:|---|---|---:|
| 1 | `apple` | `candy` | 2 |
| 2 | `before` | `wrong` | 2 |
| 3 | `can` | `walk` | 2 |
| 4 | `man` | `woman` | 2 |
| 5 | `now` | `want` | 2 |
| 6 | `orange` | `who` | 2 |
| 7 | `accident` | `jacket` | 1 |
| 8 | `africa` | `no` | 1 |
| 9 | `all` | `school` | 1 |
| 10 | `apple` | `hearing` | 1 |
| 11 | `basketball` | `kiss` | 1 |
| 12 | `bed` | `kiss` | 1 |
| 13 | `before` | `enjoy` | 1 |
| 14 | `before` | `how` | 1 |
| 15 | `black` | `hearing` | 1 |

## 4. Sequence Benchmarks: Fingerspelling CER & WLASL100 WER (`EVAL-02`)

### 4.1 Fingerspelling 50-Word `SequenceDecoder('balanced')` CER

| Metric | Value |
|---|---:|
| Total Words Evaluated | 50 |
| Total Reference Characters | 268 |
| Total Character Edits | 0 |
| Aggregate CER | 0.0000 (0.00%) |
| Exact Word Match Rate | 1.0000 (100.00%) |

### 4.2 WLASL100 Closed-Set & OOD-Gated WER

| Operating Point | Test Clips | OOD Clips | Top-1 Acc | Top-5 Acc | Closed-Set / Gated ID WER | ID Acceptance | OOD Rejection |
|---|---:|---:|---:|---:|---:|---:|---:|
| Closed-Set (No Gating) | 156 | 60 | 0.4295 | 0.7500 | 0.5705 | 1.0000 | 0.0000 |
| OOD-Gated (`calibrated`, conf>=0.35, ent<=0.65) | 156 | 60 | — | — | 0.4722 | 0.6923 | 0.5167 |
| OOD-Gated (`production_default`, conf>=0.55, ent<=0.55) | 156 | 60 | — | — | 0.3968 | 0.4038 | 0.5500 |

## 5. Single-Thread CPU & Browser-Equivalent WASM Latency (`EVAL-02`)

**Hardware & Runtime:** `AMD Ryzen 7 5800H with Radeon Graphics` | `16 cores` | `15.46 GB RAM` | `Python 3.12.16` | `onnxruntime 1.32.0` | `torch 2.15.0+cu132`

| Runtime | Model | Artifact Size (KB) | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | FPS Equiv |
|---|---|---:|---:|---:|---:|---:|---:|
| Python ORT CPU (1T) | `alphabet_mlp` | 270.9 | 0.020 | 0.029 | 0.032 | 0.022 | 45810.3 |
| Python ORT CPU (1T) | `dynamic_jz` | 135.7 | 0.056 | 0.074 | 0.090 | 0.059 | 16858.9 |
| Python ORT CPU (1T) | `wlasl100_classifier` | 2188.1 | 0.667 | 0.686 | 0.695 | 0.669 | 1495.1 |
| Node `onnxruntime-web` WASM (1T SIMD) | `alphabet_mlp` | 270.9 | 0.073 | 0.144 | 0.255 | 0.086 | 11640.7 |
| Node `onnxruntime-web` WASM (1T SIMD) | `dynamic_jz` | 135.7 | 0.154 | 0.263 | 0.637 | 0.179 | 5572.3 |
| Node `onnxruntime-web` WASM (1T SIMD) | `wlasl100_classifier` | 2188.1 | 1.334 | 1.626 | 1.720 | 1.364 | 733.3 |

### 5.1 Python Feature Preprocessing Overhead

| Operation | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| `normalize_frame` | 0.0281 | 0.0286 | 0.0377 | 0.0283 |
| `build_trajectory_tensor` | 0.0136 | 0.0142 | 0.0229 | 0.0138 |
| `resample_clip_to_fixed_length` | 0.0158 | 0.0163 | 0.0256 | 0.0160 |

## 6. Dataset Provenance & Split-Leakage Audit (`DOC-01`)

| Dataset | Train | Val | Test | OOD Val | Leakage Check |
|---|---:|---:|---:|---:|---|
| Kaggle CSV Manifests | 156,132 | 32,536 | 34,406 | — | `0` filepath overlaps |
| Alphabet NPZ (25 classes) | 21,000 | 4,500 | 4,500 | — | Mirror-before-split (no signer IDs upstream) |
| Dynamic J/Z NPZ (3 classes) | 9,436 | 2,021 | 2,024 | — | Partition-isolated synthetic + group-split recorded |
| WLASL100 NPZ (100 glosses) | 1,116 (44 signers) | 299 (10 signers) | 156 (10 signers) | 60 | `0` signer-ID overlaps (`GroupShuffleSplit`) |

See [`DATASET_CARD.md`](../DATASET_CARD.md) for full licensing, citations, and academic honesty caveats.
