---
phase: "2"
slug: "static-alphabet-modeling-cpu-browser-inference"
status: draft
nyquist_compliant: false
wave_0_complete: false
created: "2026-11-25"
---

# Phase 2 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Python Framework** | pytest 9.2.0 (`pyproject.toml`) |
| **Frontend Framework** | vitest 2.1.8 (`frontend/vite.config.ts`) |
| **Python Quick run command** | `.venv/bin/pytest tests/test_onnx_export.py -v` |
| **Python Full suite command** | `.venv/bin/pytest` |
| **Frontend Quick run command** | `npm --prefix frontend test -- -t "alphabetClassifier" --run` |
| **Frontend Full suite command** | `npm test` |
| **Estimated runtime** | ~3 seconds |

---

## Sampling Rate

- **After every task commit:** Run quick run command for modified language domain
- **After every plan wave:** Run full test suite (`npm test && .venv/bin/pytest`)
- **Before `/gsd-verify-work`:** Full suite must be green
- **Max feedback latency:** 5 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 02-01-01 | 01 | 1 | ALP-01 | T-02-01 | Dataset extraction validates image paths and feature dimensions (128 floats) | unit | `.venv/bin/pytest tests/test_dataset_extraction.py -v` | ❌ W0 | ⬜ pending |
| 02-01-02 | 01 | 1 | ALP-01 | T-02-02 | PyTorch MLP trains to $\ge 0.90$ Macro-F1 across 25 classes with symmetric hand augmentation | unit | `.venv/bin/pytest tests/test_alphabet_model.py -v` | ❌ W0 | ⬜ pending |
| 02-01-03 | 01 | 1 | ALP-01 | T-02-03 | ONNX Opset 17 export verified with $< 10^{-5}$ float difference against PyTorch outputs | unit/parity | `.venv/bin/pytest tests/test_onnx_export.py -v` | ❌ W0 | ⬜ pending |
| 02-02-01 | 02 | 2 | DEP-01, DEP-02 | T-02-04 | Web Worker initializes `onnxruntime-web` WASM SIMD and executes forward pass | unit | `npm --prefix frontend test -- -t "inference.worker" --run` | ❌ W0 | ⬜ pending |
| 02-02-02 | 02 | 2 | ALP-03 | T-02-05 | Client-side ranking emits top-3 runner-ups, applies sensitivity slider, and bypasses zero-presence frames | unit | `npm --prefix frontend test -- -t "alphabetClassifier" --run` | ❌ W0 | ⬜ pending |
| 02-02-03 | 02 | 2 | ALP-01, DEP-02 | T-02-06 | React UI integrates LiveAlphabetCard, runner-ups, and live CPU latency telemetry badge | unit/component | `npm --prefix frontend test -- -t "LiveAlphabetCard" --run` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_dataset_extraction.py` — Stubs verifying landmark extraction output schemas and symmetric mirroring
- [ ] `tests/test_alphabet_model.py` — Stubs verifying PyTorch model forward pass, tensor shape (batch, 128), and 25-class logits
- [ ] `tests/test_onnx_export.py` — Stubs asserting ONNX graph validity and numerical parity
- [ ] `frontend/src/features/__tests__/alphabetClassifier.test.ts` — Stubs testing candidate sorting, confidence thresholding, and zero-presence bypass
- [ ] `frontend/src/workers/__tests__/inference.worker.test.ts` — Stubs verifying worker message contract
- [ ] `frontend/src/__tests__/LiveAlphabetCard.test.tsx` — Stubs verifying component rendering, color codes, and top-3 candidates

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Physical handshape classification fluidity | ALP-01 | Validates real-world signing posture recognition under live webcam lighting | Hold static handshapes (A, B, C, L, V, Y) in front of active webcam and observe live letter card updates |
| Live idle / lowering transitions | ALP-03 | Validates natural transition dynamics when signer lowers hand | Lower hand below camera frame; confirm letter card immediately switches to Idle state |
| Sensitivity slider responsiveness | ALP-03 | Validates interactive sensitivity tuning | Drag slider from 0.50 to 0.90; observe confidence threshold cutoff shifting in real time |
| CPU inference latency verification | DEP-01, DEP-02 | Hardware latency measurement | Inspect live telemetry badge; assert latency $\le 10\text{ms}$ on CPU without UI stutter |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 5s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
