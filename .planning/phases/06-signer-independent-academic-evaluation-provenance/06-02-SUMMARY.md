---
phase: 06-signer-independent-academic-evaluation-provenance
plan: 02
subsystem: evaluation
tags: [cer, wer, sequence-decoder, onnxruntime, wasm, latency, ood-gating]
requires:
  - phase: 02-static-alphabet-modeling-cpu-browser-inference
    provides: "alphabet_mlp.onnx and single-thread WASM SIMD inference contract"
  - phase: 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
    provides: "SequenceDecoder('balanced') and dynamic_jz.onnx"
  - phase: 04-isolated-vocabulary-recognition
    provides: "wlasl100_classifier.onnx, test.npz, ood_val.npz, and MSP+entropy OOD gating"
  - phase: 05-intermediate-representation-guardrailed-llm-interpretation
    provides: "IntermediateRecord v1.0 Pydantic schema in backend/schemas.py"
provides:
  - "Standardized 50-word TypeScript SequenceDecoder CER replay benchmark (frontend/src/features/cerBenchmark.ts)"
  - "WLASL100 closed-set/OOD-gated WER evaluator and IntermediateRecord v1.0 session scorer (scripts/evaluate_wer.py)"
  - "Single-thread Python ORT CPU and Node onnxruntime-web WASM CPU latency benchmarks (scripts/benchmark_latency.py, frontend/scripts/benchmark_wasm.mjs)"
affects: [06-03, EVALUATION_REPORT]
tech-stack:
  added: []
  patterns:
    - "Production TypeScript SequenceDecoder('balanced') 30 FPS replay for CER evaluation"
    - "Single-thread CPU/WASM pinning (intra_op_num_threads=1, numThreads=1, simd=true)"
    - "Strict Pydantic IntermediateRecord v1.0 validation for raw-token session scoring"
key-files:
  created:
    - frontend/src/features/cerBenchmark.ts
    - frontend/src/features/__tests__/cerBenchmark.test.ts
    - frontend/scripts/benchmark_wasm.mjs
    - scripts/evaluate_wer.py
    - scripts/benchmark_latency.py
    - tests/test_wer_latency.py
  modified: []
decisions:
  - "Apply numerically stable softmax to wlasl100_classifier.onnx raw logits in evaluate_wer.py before computing MSP and normalized Shannon entropy"
  - "Use deterministic seeded replay through SequenceDecoder('balanced') at 33.33 ms/frame with lateral bounce / release-gap and 500 ms dynamic J/Z cooldowns"
metrics:
  duration: 4min
  completed_date: 2026-12-11
status: complete
actuals:
  tokens: 8629
  tasks: 3
  commits: 3
  plan_head_before: 386876682d2504de9389c6c5198620b757aa62af
  plan_head_after: 00dc08456da1ca49932b7d44490569991d6d4d53
---

# Phase 06 Plan 02: Sequence Benchmarking (CER/WER) & CPU/WASM Latency Summary

**TypeScript `SequenceDecoder` 50-word CER replay, WLASL100 closed-set/OOD-gated WER & `IntermediateRecord` session scorer, and single-thread Python ORT + Node `onnxruntime-web` WASM CPU latency benchmarks.**

## Performance

- **Duration:** 4 min
- **Started:** 2026-12-11T16:24:33Z
- **Completed:** 2026-12-11T16:28:42Z
- **Tasks:** 3
- **Files created:** 6

## Accomplishments

1. **TypeScript 50-word CER replay (`frontend/src/features/cerBenchmark.ts`, `frontend/src/features/__tests__/cerBenchmark.test.ts`):**
   - Implemented `FIFTY_WORD_SUITE` (50 distinct uppercase A–Z words covering all 26 letters, double-letter pairs such as `HELLO`, `JAZZ`, `PIZZA`, `LETTER`, `BOOK`, and dynamic `J`/`Z` strokes).
   - Implemented `computeLevenshteinDistance`, `computeCer`, and `runSequenceDecoderCerBenchmark` driving `new SequenceDecoder('balanced')` at `33.33` ms/frame with release gaps, lateral anchor bounces, and 500 ms dynamic `J`/`Z` cooldowns.
   - Verified with 4 Vitest unit tests (plus `privacy.test.ts` — 8/8 total passed).

2. **WLASL100 WER & `IntermediateRecord` Session Scorer (`scripts/evaluate_wer.py`):**
   - Implemented pure-Python `compute_edit_distance`, `compute_normalized_entropy` (matching `vocabGating.ts`), and `evaluate_wlasl_wer` scoring `wlasl100_classifier.onnx` via single-thread `onnxruntime` on `test.npz` (156 clips) and `ood_val.npz` (60 clips) at both calibrated `(0.35, 0.65)` and production-default `(0.55, 0.55)` OOD thresholds.
   - Implemented `score_intermediate_session` validating untrusted session JSON strictly via `backend.schemas.IntermediateRecord.model_validate_json` (`extra="forbid"`) and scoring CER/WER strictly on raw `token.value` strings.

3. **Single-Thread Python ORT & Node WASM Latency Benchmarks (`scripts/benchmark_latency.py`, `frontend/scripts/benchmark_wasm.mjs`, `tests/test_wer_latency.py`):**
   - Benchmarked `alphabet_mlp.onnx`, `dynamic_jz.onnx`, and `wlasl100_classifier.onnx` at `batch_size=1` under `intra_op_num_threads=1` (Python ORT CPU) and `numThreads=1, simd=true` (Node `onnxruntime-web` WASM), alongside `normalize_frame`, `build_trajectory_tensor`, and `resample_clip_to_fixed_length` preprocessing overhead and hardware metadata.
   - Verified with 4 Pytest tests in `tests/test_wer_latency.py` (4/4 passed).

## Task Commits

1. **Task 1: TypeScript 50-word CER benchmark & Node WASM runner** — `7c028d1` (feat)
2. **Task 2: WLASL100 closed-set/OOD-gated WER & session scorer** — `113e596` (feat)
3. **Task 3: Single-thread Python ORT & Node WASM latency benchmarks** — `00dc084` (feat)

## Deviations from Plan

None - plan executed as written.

## Self-Check: PASSED

- All 6 created files exist on disk.
- All 3 task commits (`7c028d1`, `113e596`, `00dc084`) are ancestors of `HEAD`.
- `tests/test_wer_latency.py`: 4 passed in 2.00s.
- `frontend/src/features/__tests__/cerBenchmark.test.ts` + `src/__tests__/privacy.test.ts`: 8 passed in 457ms.
