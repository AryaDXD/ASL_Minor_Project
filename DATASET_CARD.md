# Dataset Card — ASL Interpreter

This document provides unified provenance, licensing, preprocessing, split methodology, and academic honesty documentation for all three datasets used in the ASL Interpreter system (`DOC-01`, `project.md` §5.5).

No raw image archives, video files, or private webcam recordings are committed to version control. Only deterministic split manifests (`data/splits/*.csv`) and extracted landmark feature archives (`data/features/**/*.npz`) are used during model training and evaluation.

---

## Summary Comparison

| Dataset | Task | Classes | Train | Val | Test | OOD Val | Signer IDs | Split Strategy |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Kaggle ASL Alphabet** | Static Fingerspelling (`A–Y` excl. `J`, `Z` + `nothing`) | 25 | 21,000 | 4,500 | 4,500 | — | Not provided | 70/15/15 source-image split **before** symmetric mirroring |
| **Phase 3 Dynamic J/Z** | Motion Letters (`J`, `Z`, `Non-Dynamic`) | 3 | 9,436 | 2,021 | 2,024 | — | Partitioned + take/signer group split | Partition-isolated synthetic strokes + group-split recorded clips |
| **WLASL100** | Isolated Word Glosses | 100 | 1,116 | 299 | 156 | 60 | 64 total (44 / 10 / 10) | Strict signer-independent `GroupShuffleSplit` (`0` overlap) |

---

## Dataset 1: Kaggle ASL Alphabet (Static Fingerspelling)

### Provenance & Licensing
- **Official Name:** ASL Alphabet Dataset (Kaggle)
- **Source URL:** https://www.kaggle.com/datasets/grassknoted/asl-alphabet
- **Version / Date Accessed:** Kaggle v1 (accessed November 2026)
- **License & Permitted Use:** Public / Kaggle Community Dataset (academic and non-commercial research use; consult Kaggle dataset page for redistribution terms).
- **Citation:**
  ```bibtex
  @misc{kaggle_asl_alphabet,
    author = {Akash Nagaraj},
    title = {ASL Alphabet},
    year = {2018},
    publisher = {Kaggle},
    howpublished = {\url{https://www.kaggle.com/datasets/grassknoted/asl-alphabet}}
  }
  ```

### Distribution & Labels
- **Raw Dataset:** 87,000 RGB images across 29 classes (`A–Z`, `space`, `del`, `nothing`), 3,000 images per class.
- **Target Subset (25 Static Classes):** Motion letters `J` and `Z` are excluded from the static classifier (handled by Dataset 2), and `space` / `del` are handled as UI/decoder controls, leaving 24 static letters (`A–I`, `K–Y`) plus `nothing` (25 classes total).
- **Extracted Feature Counts:** `21,000` train / `4,500` val / `4,500` test (`30,000` total mirrored feature vectors).
- **Underlying CSV Manifest (`data/splits/*.csv`):** `156,132` train / `32,536` val / `34,406` test rows (`0` filepath overlap across splits).

### Preprocessing & Missing/Corrupt Data
- **Landmark Extraction:** MediaPipe Hand Landmarker (`hand_landmarker.task`, `num_hands=2`) extracts 21 3D landmarks per detected hand.
- **Canonical 128-Float Normalization (`asl/features/normalization.py`):**
  - Left hand mapped to Slot 0 (`0..63`, presence flag at index `63`), Right hand mapped to Slot 1 (`64..127`, presence flag at index `127`).
  - Wrist-centered (`P_i - P_0`) and scaled by rigid palm length `d_palm = max(||P_9 - P_0||, 1e-6)`.
- **Missing Detections:** Images with zero detected hands are retained only for the `nothing` class (represented as an all-zero 128-float vector with presence flags `0.0`) or discarded for signed letters.

### Split Methodology & Academic Honesty Caveat
- **Split Methodology:** `600` unique source images per class are partitioned `70% / 15% / 15%` (`420 / 90 / 90` source images per class) **before** applying symmetric horizontal mirroring (`x -> -x` and Slot 0 / Slot 1 swap), doubling each partition to `840 / 180 / 180` per class (`21,000 / 4,500 / 4,500` total).
- **Academic Honesty Caveat:** Mirror-before-split strictly prevents mirrored twin leakage between train and test sets. However, the upstream Kaggle ASL Alphabet dataset does **not** publish signer IDs and contains sequential frames recorded from a small number of subjects/backgrounds; therefore, visually similar frames from the same subject may appear across partitions. Static alphabet accuracy (`96.52%` Macro-F1) reflects this dataset's benchmark properties rather than true unseen-signer generalization.

---

## Dataset 2: Phase 3 Dynamic J/Z (Motion Letters)

### Provenance & Licensing
- **Official Name:** ASL Interpreter Phase 3 Dynamic J/Z Trajectory Dataset
- **Source:** Constructed internally by `scripts/prepare_dynamic_data.py` from partitioned Phase 2 `alphabet_{train,val,test}.npz` handshapes (`I` and `D`/`1` base poses) combined with recorded landmark-only webcam clips (`data/raw/dynamic_letters/*.npz`, never raw video).
- **Version / Date Created:** November 2026
- **License & Permitted Use:** Project-authored synthetic & landmark-only dataset (MIT / academic project use).

### Distribution & Labels
- **Classes (3):** `J` (index `0`), `Z` (index `1`), `Non-Dynamic` (index `2`).
- **Sample Counts:** `9,436` train / `2,021` val / `2,024` test (`13,481` total `(24, 140)` sequences).
- **Class Breakdown:**
  - Train (`9,436`): `J=2,961`, `Z=2,946`, `Non-Dynamic=3,529` (includes `27` recorded webcam clips).
  - Val (`2,021`): `J=633`, `Z=633`, `Non-Dynamic=755` (includes `6` recorded webcam clips).
  - Test (`2,024`): `J=636`, `Z=633`, `Non-Dynamic=755` (includes `9` recorded webcam clips).
- **Hard Negative Subtypes (`sample_tags`):** `static_i_hold`, `static_d_hold`, `lateral_i_bounce`, `lateral_d_bounce`, `partial_j`, `partial_z`, `transition`, and `other_or_idle`.

### Preprocessing & Split Methodology
- **140-Float Trajectory Tensor (`asl/features/trajectory.py`):** 24-frame sliding window (`T=24`) concatenating the 128-float canonical hand tensor with 12 palm-scaled wrist velocity and window-centered position features for Slot 0 and Slot 1.
- **Partition Isolation:** Synthetic `J`, `Z`, and hard-negative trajectories for `dynamic_train`, `dynamic_val`, and `dynamic_test` are synthesized strictly from `alphabet_train.npz`, `alphabet_val.npz`, and `alphabet_test.npz` respectively, preventing any cross-split handshape leakage. Recorded webcam landmark clips are group-split by `(signer_id, take_id)` via `GroupShuffleSplit` prior to mirroring augmentation.

### Academic Honesty Caveat
- **Synthetic Bootstrap & Small Real Test Supplement:** `99.7%` of `dynamic_{train,val,test}` samples are procedurally synthesized stroke trajectories over real static MediaPipe handshapes, supplemented by `42` real recorded webcam landmark clips (`27` train, `6` val, `9` test). While the synthetic hard negatives effectively eliminate false-positive `J`/`Z` triggers on static holds and lateral double-letter bounces, real-world continuous signing across diverse signers is only lightly represented in the test split.

---

## Dataset 3: WLASL100 (Isolated Word Vocabulary)

### Provenance & Licensing
- **Official Name:** Word-Level American Sign Language (WLASL) — WLASL100 Subset
- **Source URL:** https://dxli94.github.io/WLASL/ (GitHub: https://github.com/dxli94/WLASL)
- **Version / Date Accessed:** WLASL v0.3 (`WLASL_v0.3.json`, accessed December 2026)
- **License & Permitted Use:** Computational Use of Data Agreement (C-UDA) — strictly for academic and non-commercial research.
- **Citation:**
  ```bibtex
  @inproceedings{li2020word,
    title={Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison},
    author={Li, Dongxu and Rodriguez, Cristian and Yu, Xin and Li, Hongdong},
    booktitle={The IEEE Winter Conference on Applications of Computer Vision},
    pages={1459--1469},
    year={2020}
  }
  ```

### Distribution, Signers & Labels
- **Classes:** 100 isolated ASL word glosses (`book`, `drink`, `computer`, `before`, `chair`, ...).
- **In-Distribution Sample & Signer Counts (`data/features/wlasl100/`):**
  - **Train:** `1,116` samples across `44` unique signers covering `100/100` classes.
  - **Val:** `299` samples across `10` unique signers covering `97/100` classes.
  - **Test:** `156` samples across `10` unique signers covering `86/100` classes.
  - **Total Signers:** `64` unique signers with **0 overlap** across `(train, val)`, `(train, test)`, and `(val, test)`.
- **Out-of-Distribution Validation (`ood_val.npz`):** `60` non-WLASL100 gloss clips used to calibrate and evaluate MSP + Shannon entropy OOD gating.

### Preprocessing & Missing/Corrupt Data
- **Landmark Extraction (`scripts/extract_wlasl_landmarks.py`):** Decodes video clips via OpenCV, runs MediaPipe Hand Landmarker (`num_hands=2`), normalizes each frame to 128 floats, resamples variable-length clips to fixed `T=32` via `resample_clip_to_fixed_length`, and builds `(32, 140)` trajectory tensors.
- **Missing/Corrupt Clips:** Broken upstream URLs or clips where fewer than the minimum valid hand frames are detected are logged and excluded prior to splitting.

### Split Methodology & Academic Honesty Caveat
- **Signer-Independent Split Methodology:** Clips are partitioned strictly by `signer_id` using `GroupShuffleSplit` **before** applying `mirror_sequence` augmentation. Automated auditing (`scripts/audit_datasets.py`) confirms `0` signer-ID overlap between `train`, `val`, and `test`.
- **Academic Honesty Caveat:** Enforcing strict signer-disjoint splits causes some rare glosses in WLASL100 to have zero clips in the held-out test set (`86/100` classes represented across `156` test clips). Furthermore, recognizing 100 isolated glosses solely from 21-point hand landmarks (without facial expressions, body pose, or non-manual markers) on unseen signers is inherently challenging, yielding `42.95%` Top-1 accuracy (`36.66%` Macro-F1, `57.05%` closed-set WER). These numbers are reported transparently without data leakage or post-hoc filtering.
