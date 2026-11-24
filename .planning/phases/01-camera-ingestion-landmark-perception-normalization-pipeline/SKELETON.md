# Walking Skeleton — ASL Interpreter

**Phase:** 1
**Generated:** 2026-11-24

## Capability Proven End-to-End

A user can open the local web application in a browser, grant webcam access, view a horizontally mirrored live preview with non-blocking status alerts, observe real-time 3D hand tracking skeleton overlays on detected hands, and process deterministically normalized 128-float landmark tensors verified identical between Python and TypeScript.

## Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Frontend Framework | React 18/19 + Vite 6 + TypeScript 5.7 | Clean client-side SPA with native ES modules, fast HMR, and zero-overhead WebAssembly asset loading. |
| Styling & Icons | Tailwind CSS 3.4 + Lucide React | Responsive high-contrast accessible layout for camera feeds, status badges, and controls. |
| Computer Vision Engine | Google MediaPipe Tasks Vision JS (^0.10.14) | Client-side CPU landmark extraction running locally via WebAssembly with zero server roundtrips. |
| Feature Normalization | 128-float tensor (Wrist at origin, rigid palm bone $d_{palm}$ scale) | Invariant representation across user distance and hand shapes without distorting phonemic palm orientation (D-01–D-04). |
| Parity Rig | Standalone JSON fixtures shared by Pytest and Vitest | Cross-language mathematical identity (< 1e-5) guaranteeing model feature compatibility before training (D-05, D-06, D-08). |
| Privacy Boundary | Local-only in-memory frame processing | Zero video streaming across network; webcam frames never leave local RAM (DEP-03). |
| Directory layout | `frontend/` (React SPA) + `src/asl/` (Python ML core) + `tests/` (Parity fixtures) | Clean separation of client perception and offline training pipelines sharing identical mathematical schemas. |

## Stack Touched in Phase 1

- [x] Project scaffold (Python 3.12 venv, Vite frontend, TypeScript 5.7, Tailwind CSS, Pytest, Vitest)
- [x] Camera Ingestion — live horizontally mirrored webcam feed with device enumeration and selection (CAM-01, CAM-02)
- [x] Local Perception — MediaPipe Tasks Vision JS 21 3D hand landmark tracking (LND-01)
- [x] Visual Overlay — toggleable canvas skeleton overlay with joint dots and bone lines (LND-02)
- [x] Feature Normalization — deterministic 128-float tensor with Python/TypeScript parity (LND-03, LND-04)
- [x] Privacy Boundary — strictly local in-memory frame processing with zero remote streaming (DEP-03)

## Out of Scope (Deferred to Later Slices)

- Static alphabet classification model & ONNX Runtime Web WASM inference (Phase 2: ALP-01, ALP-03, DEP-01, DEP-02)
- Stateful sequence debouncing, candidate previews, and dynamic letters J/Z (Phase 3: ALP-02, BUF-01, BUF-02, BUF-03)
- Bounded vocabulary sign recognition (WLASL100) and Push-to-Sign boundary controls (Phase 4: SGN-01, SGN-02, SGN-03)
- FastAPI translation proxy, LLM interpretation, and Web Speech TTS (Phase 5: INT-01, INT-02, LLM-01, LLM-02, LLM-03, TTS-01)
- Signer-independent academic evaluation benchmarks and DATASET_CARD.md (Phase 6: EVAL-01, EVAL-02, DOC-01)

## Subsequent Slice Plan

Each later phase adds one vertical slice on top of this skeleton without altering its architectural decisions:

- Phase 2: Static Alphabet Modeling & CPU Browser Inference (A-Z static letters via ONNX WASM)
- Phase 3: Stateful Fingerspelling Buffer & Dynamic Letter Recognition (J/Z trajectories and debounced buffer)
- Phase 4: Isolated Vocabulary Recognition (WLASL100 words via Push-to-Sign)
- Phase 5: Intermediate Representation & Guardrailed LLM Interpretation (FastAPI LLM interpretation & TTS)
- Phase 6: Signer-Independent Academic Evaluation & Provenance (Evaluation benchmarks and dataset card)
