---
phase: "04"
slug: "isolated-vocabulary-recognition"
status: validated
nyquist_compliant: true
wave_0_complete: true
created: "2026-12-10"
---

# Phase 04 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | `pytest 9.2.0` (Python) + `vitest 2.1.9` (Frontend) |
| **Config file** | `pyproject.toml`, `frontend/vite.config.ts` |
| **Quick run command** | `/home/rouqh/asl3/.venv/bin/pytest -q && npm --prefix /home/rouqh/asl3/frontend test -- --run` |
| **Full suite command** | `/home/rouqh/asl3/.venv/bin/pytest && npm --prefix /home/rouqh/asl3/frontend test -- --run && npm --prefix /home/rouqh/asl3/frontend run build` |
| **Estimated runtime** | ~10 seconds |

---

## Sampling Rate

- **After every task commit:** Relevant unit test file (`pytest tests/test_<mod>.py` or `npm --prefix /home/rouqh/asl3/frontend test -- <file> --run`)
- **After every plan wave:** Full `pytest` + `vitest --run`
- **Before `/gsd-verify-work`:** Full suite green + `npm --prefix /home/rouqh/asl3/frontend run build` clean
- **Max feedback latency:** 15 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 04-01-01 | 01 | 1 | SGN-01 | T-04-01 | Reject non-finite landmarks (`Number.isFinite`) in `clip_resampler.py` & `clipResampler.ts` | unit / parity | `/home/rouqh/asl3/.venv/bin/pytest tests/test_clip_resampler.py && npm --prefix /home/rouqh/asl3/frontend test -- src/features/__tests__/clipResampler.test.ts --run` | ✅ | ✅ green |
| 04-01-02 | 01 | 1 | SGN-01 | — | `WlaslBiGRU` `(B, 32, 140) → (B, 100)`, `--bootstrap-synthetic`, ONNX Opset 17 ORT parity | unit | `/home/rouqh/asl3/.venv/bin/pytest tests/test_wlasl_model.py tests/test_wlasl_onnx_export.py` | ✅ | ✅ green |
| 04-02-01 | 02 | 1 | SGN-01 | T-04-02 | Validate finite `32*140` tensor in `inference.worker.ts` `INIT_VOCAB` & `CLASSIFY_CLIP` | unit | `npm --prefix /home/rouqh/asl3/frontend test -- src/workers/__tests__/inference.worker.test.ts --run` | ✅ | ✅ green |
| 04-02-02 | 02 | 1 | SGN-03 | — | `vocabGating.ts` MSP + Normalized Entropy + insufficient-frames/clip-too-short `Unknown / Other` rejection | unit | `npm --prefix /home/rouqh/asl3/frontend test -- src/features/__tests__/vocabGating.test.ts --run` | ✅ | ✅ green |
| 04-03-01 | 03 | 2 | SGN-02 | T-04-03 | `usePushToSign` Spacebar hold/release, focus guard, blur/mode-switch/camera-stop reset, `MIN_CLIP_FRAMES=6`, `MAX_CLIP_FRAMES=120` | unit | `npm --prefix /home/rouqh/asl3/frontend test -- src/hooks/__tests__/usePushToSign.test.ts --run` | ✅ | ✅ green |
| 04-03-02 | 03 | 2 | SGN-02, SGN-03 | — | `ModeSwitcher` (preserving `bufferText`), `PushToSignButton`, `VocabularyCard` (Top-3, chips, Clear), `SensitivitySlider` | component | `npm --prefix /home/rouqh/asl3/frontend test -- src/__tests__/vocabularyMode.test.tsx --run` | ✅ | ✅ green |
| 04-03-03 | 03 | 2 | DEP-03 | T-04-04 | Zero-streaming privacy audit of all new Phase 4 frontend files | static/runtime | `npm --prefix /home/rouqh/asl3/frontend test -- src/__tests__/privacy.test.ts --run` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [x] `tests/test_clip_resampler.py`, `tests/test_wlasl_model.py`, `tests/test_wlasl_onnx_export.py`
- [x] `frontend/src/features/__tests__/clipResampler.test.ts`, `frontend/src/features/__tests__/vocabGating.test.ts`
- [x] `frontend/src/hooks/__tests__/usePushToSign.test.ts`, `frontend/src/__tests__/vocabularyMode.test.tsx`
- [x] Extend `frontend/src/__tests__/privacy.test.ts` `filesToAudit` list with all new Phase 4 files

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Live webcam Push-to-Sign Spacebar hold & release with real hand | SGN-01, SGN-02, SGN-03 | Requires physical webcam + MediaPipe hand tracking | Switch to Vocabulary mode, hold Spacebar while signing, release to verify gloss prediction or `Unknown / Other` badge |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 15s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** validated

## Validation Audit 2026-12-10

| Metric | Count |
|---|---|
| Gaps found | 0 |
| Resolved | 0 |
| Escalated | 0 |
