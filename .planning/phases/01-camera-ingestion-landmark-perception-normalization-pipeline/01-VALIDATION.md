---
phase: "01"
slug: "camera-ingestion-landmark-perception-normalization-pipeline"
status: validated
nyquist_compliant: true
wave_0_complete: false
created: "2026-11-24"
---

# Phase 01 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Pytest `9.2.0` (Python) + Vitest `^2.1.0` (TypeScript) |
| **Config file** | `frontend/vite.config.ts` (Vitest) & `pyproject.toml` |
| **Quick run command** | `.venv/bin/pytest tests/test_normalization_parity.py -x` |
| **Full suite command** | `npm run test:parity` |
| **Estimated runtime** | ~5 seconds |

---

## Sampling Rate

- **After every task commit:** Run `.venv/bin/pytest tests/test_normalization_parity.py -x` or `npm --prefix frontend test -- -t "normalization" --run`
- **After every plan wave:** Run `npm run test:parity`
- **Before `/gsd-verify-work`:** Full suite must be green
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 01-01-01 | 01 | 0 | LND-03 | T-01-02 | Clamps $d_{palm} \ge 10^{-6}$ to prevent division-by-zero DoS | unit | `.venv/bin/pytest tests/test_normalization_parity.py` | ❌ W0 | ⬜ pending |
| 01-01-02 | 01 | 0 | LND-04 | — | Mathematical parity $< 10^{-5}$ float32 tolerance | integration | `npm run test:parity` | ❌ W0 | ⬜ pending |
| 01-02-01 | 02 | 1 | CAM-01 | T-01-01 | Enforces local-only video stream; no frame streaming | component | `npm --prefix frontend test -- -t "CameraFeed" --run` | ❌ W0 | ⬜ pending |
| 01-02-02 | 02 | 1 | CAM-02 | T-01-03 | Sanitizes deviceId and label rendering against DOM XSS | component | `npm --prefix frontend test -- -t "DeviceSelector" --run` | ❌ W0 | ⬜ pending |
| 01-02-03 | 02 | 1 | CAM-03 | — | Shows non-blocking visual alerts on permission error | component | `npm --prefix frontend test -- -t "StatusAlerts" --run` | ❌ W0 | ⬜ pending |
| 01-03-01 | 03 | 2 | LND-01 | — | Initializes MediaPipe HandLandmarker in VIDEO mode | hook | `npm --prefix frontend test -- -t "useHandLandmarker" --run` | ❌ W0 | ⬜ pending |
| 01-03-02 | 03 | 2 | LND-02 | — | Toggles canvas skeleton overlay rendering | component | `npm --prefix frontend test -- -t "SkeletonOverlay" --run` | ❌ W0 | ⬜ pending |
| 01-03-03 | 03 | 2 | DEP-03 | T-01-01 | Verifies zero network transmission of frame data | security | `npm --prefix frontend test -- -t "privacy" --run` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/fixtures/normalization_golden.json` — Standalone golden normalization vectors (D-05, D-07)
- [ ] `src/asl/features/normalization.py` — Python landmark normalization implementation
- [ ] `tests/test_normalization_parity.py` — Pytest parity verification suite
- [ ] `frontend/src/features/normalization.ts` — TypeScript landmark normalization implementation
- [ ] `frontend/src/features/__tests__/normalization.test.ts` — Vitest parity verification suite
- [ ] Root `package.json` with `"test:parity"` script

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Physical webcam access and live mirroring | CAM-01 | Hardware webcams cannot be accessed in headless sandbox CI | Open `http://localhost:5173` in Chrome/Firefox, permit camera access, confirm horizontally mirrored video feed |
| Real-time skeleton tracking fluidity | LND-01, LND-02 | Live landmark tracking feedback requires physical hand motion | Hold hands in front of camera, toggle skeleton overlay, verify joints track fingers in real time |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 10s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
