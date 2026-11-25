# ASL Interpreter

## What This Is

An academic BTech CSE / AI-ML machine-learning system for real-time American Sign Language (ASL) fingerspelling and isolated vocabulary recognition from a live webcam feed in the browser with CPU inference. It features a stateful sequence decoder and an optional backend service using a language model to interpret recognized glosses into readable English.

## Core Value

A reproducible, honest end-to-end perception-to-deployment pipeline connecting webcam landmark extraction, static and temporal sign recognition, sequence decoding, and CPU browser inference with server-side LLM interpretation.

## Requirements

### Validated

- ✓ **CAM-01**: Browser webcam capture with user permissions, device selection, and start/stop controls — Phase 1
- ✓ **LND-01**: MediaPipe Hand Landmarker extraction for up to 2 hands in JavaScript with debug landmark visualization — Phase 1
- ✓ **LND-02**: Deterministic landmark normalization pipeline ensuring parity between Python training and browser inference — Phase 1
- ✓ **ALP-01**: Static ASL alphabet classification (A–Z excluding dynamic letters) using normalized landmark features — Phase 2
- ✓ **DEP-01**: Browser-based CPU deployment using ONNX Runtime Web (WASM) and MediaPipe Tasks Vision JS without Python requirements for end users — Phase 2

### Active

- [ ] **ALP-02**: Dynamic letter classification for J and Z using temporal sequence modeling
- [ ] **BUF-01**: Stateful fingerspelling buffer with duplicate suppression, stable-duration voting, SPACE, DELETE, CLEAR, and manual correction
- [ ] **SGN-01**: Isolated vocabulary sign classification from bounded temporal clips on WLASL100 baseline with unknown/other rejection
- [ ] **INT-01**: Structured intermediate JSON representation separating visual recognition predictions from language interpretation
- [ ] **LLM-01**: FastAPI backend endpoint with constrained LLM prompt for gloss-to-English interpretation, keeping API keys secure
- [ ] **EVAL-01**: Rigorous evaluation protocol reporting per-class metrics, confusion matrices, signer generalization, CER/WER, and CPU latency/FPS
- [ ] **DOC-01**: Dataset provenance tracking with DATASET_CARD.md documentation and reproducible training/split pipelines

### Out of Scope

- [Unrestricted continuous conversational ASL translation] — Substantially harder research problem involving temporal segmentation, linguistic grammar, and non-manual signals; deferred to advanced research extension
- [Recognizing every ASL sign / unbounded vocabulary] — Initial scope focused on fingerspelling (A–Z) and WLASL100 isolated vocabulary
- [Relying on facial expressions or body grammar in initial models] — Hand landmarks are the starting representation; pose/face deferred until baseline is verified
- [Streaming video to external servers or LLMs] — Raw camera frames stay on-device; only explicit structured recognition records are sent to backend
- [Replacing certified human interpreters or claiming complete accessibility] — Academic prototype requiring testing with Deaf and ASL-fluent community before communication claims
- [Requiring dedicated GPU for client inference] — Deployment target is standard CPU execution in web browsers via ONNX Runtime Web WASM

## Context

- Academic BTech CSE / AI-ML project (final year).
- Development environment: Linux laptop with NVIDIA GPU (16 GB RAM) for local PyTorch training and experiments.
- Deployment environment: Web browser (React + TypeScript) with client-side landmark extraction (MediaPipe Tasks Vision JS) and ONNX Runtime Web WASM CPU inference.
- Backend: Python FastAPI service for secure LLM API interactions.
- Datasets: Kaggle ASL Alphabet (fingerspelling), WLASL100 (isolated signs), ASL Citizen (generalization), How2Sign (future continuous research).
- MediaPipe landmark representation: 21 landmarks × 3 coordinates per hand (x, y, z), handedness, and presence mask.
- Python/Browser parity testing required for normalization and inference consistency.

## Constraints

- **Platform**: Browser deployment with CPU inference (WASM) — Must run smoothly on standard laptops without dedicated GPUs.
- **Privacy**: Raw webcam frames remain local on-device — Never streamed to backend or third-party LLMs.
- **Security**: LLM API keys must stay server-side behind FastAPI — No frontend exposure.
- **Linguistic**: Must strictly respect ASL grammar and conventions — Not British/Indian sign language, and distinct from signed English.
- **Reproducibility**: Signer-independent data splits and versioned datasets — Prevent data leakage between train and test sets.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Hand landmarks as primary initial visual representation | Low computational overhead, privacy-preserving, runs efficiently on CPU | ✓ Validated — Phase 1–2 (96.52% Macro-F1 across 25 static classes) |
| Separate static alphabet model from temporal dynamic model (J/Z) | J and Z require movement trajectory and cannot be accurately classified from static single-frame poses | ✓ Static branch validated (Phase 2); dynamic J/Z queued for Phase 3 |
| Structured intermediate JSON before LLM translation | Decouples computer vision errors from LLM hallucinations; preserves raw recognized sequence | — Pending |
| PyTorch training offline, ONNX Runtime Web (WASM) for browser inference | Leverage NVIDIA GPU for training while ensuring universal, zero-install CPU deployment in browser | ✓ Validated — Phase 2 (Opset 17 parity < 1e-5, single-thread WASM SIMD) |
| Client-side MediaPipe Tasks Vision JS + Web Workers | Eliminates server video streaming latency and preserves user privacy | ✓ Validated — Phase 1–2 (sub-10ms worker inference + zero-streaming) |
| Partition unique source images before symmetric hand mirroring | Prevents mirrored twin leakage between train and test splits while preserving handedness invariance | ✓ Validated — Phase 2 (96.52% Macro-F1 on leak-free split) |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-11-25 after Phase 2*
