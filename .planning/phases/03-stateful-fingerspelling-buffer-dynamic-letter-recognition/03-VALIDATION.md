---
phase: "3"
slug: "stateful-fingerspelling-buffer-dynamic-letter-recognition"
status: draft
nyquist_compliant: false
wave_0_complete: false
created: "2026-11-25"
---

# Phase 3 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Python Framework** | `pytest 9.2.0` (`pyproject.toml`) |
| **Frontend Framework** | `vitest 2.1.9` (`frontend/vite.config.ts`, `environment: 'node'`) |
| **Python Quick run command** | `.venv/bin/pytest tests/test_trajectory_parity.py tests/test_dynamic_model.py tests/test_dynamic_onnx_export.py -v` |
| **Python Full suite command** | `.venv/bin/pytest` |
| **Frontend Quick run command** | `npm --prefix frontend test -- -t "sequenceDecoder\|trajectory\|bufferControls" --run` |
| **Frontend Full suite command** | `npm test && npm --prefix frontend run build` |
| **Estimated runtime** | ~4 seconds |

---

## Sampling Rate

- **After every task commit:** Run quick run command for modified Python or TypeScript domain (`< 5s`)
- **After every plan wave:** Run `.venv/bin/pytest && npm test && npm --prefix frontend run build`
- **Before `/gsd-verify-work`:** Full suite must be green
- **Max feedback latency:** 5 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 03-01-01 | 01 | 1 | ALP-02 | T-03-01 / V5 | `trajectory.py` & `trajectory.ts` build 140-float `(24, 140)` tensors with `< 1e-5` parity and finite validation | parity | `.venv/bin/pytest tests/test_trajectory_parity.py -v && npm --prefix frontend test -- -t "trajectory" --run` | ❌ W0 | ⬜ pending |
| 03-01-02 | 01 | 1 | ALP-02 | T-03-02 / V8 | `record_dynamic_letters.py` persists landmark coordinates only (`allow_pickle=False`) on unflipped frames | unit | `.venv/bin/pytest tests/test_trajectory_parity.py -v` | ❌ W0 | ⬜ pending |
| 03-02-01 | 02 | 1 | BUF-01, BUF-02 | — | `SequenceDecoder` Balanced dwell + dynamic `J`/`Z` instant-commit tracer slice | unit | `npm --prefix frontend test -- -t "sequenceDecoder" --run` | ❌ W0 | ⬜ pending |
| 03-02-02 | 02 | 1 | BUF-01, BUF-02 | — | `SequenceDecoder` presets, `500ms` `'I'`/`'D'` suppression, and release/lateral-bounce repeat rules | unit | `npm --prefix frontend test -- -t "sequenceDecoder" --run` | ❌ W0 | ⬜ pending |
| 03-02-03 | 02 | 1 | BUF-03, D-09 | T-03-03, T-03-04 / V5 | `bufferControls`, `CommitAudioCue`, and `useFingerspellingBuffer` handle SPACE/BACKSPACE/CLEAR/PAUSE, focus guard, and Standby preservation | unit | `npm --prefix frontend test -- -t "bufferControls" --run` | ❌ W0 | ⬜ pending |
| 03-03-01 | 03 | 2 | ALP-02 | T-03-05 / V14 | `prepare_dynamic_data.py` splits sources before augmentation and `DynamicJZGRU` validates forward/gradient shapes | unit | `.venv/bin/pytest tests/test_dynamic_model.py -v` | ❌ W0 | ⬜ pending |
| 03-03-02 | 03 | 2 | ALP-02 | T-03-06 / V14 | `train_dynamic.py` achieves Macro-F1 >= 0.90 and < 2% false positives on static `'I'`/`'D'` holds & bounces | integration | `.venv/bin/pytest tests/test_dynamic_model.py -v` | ❌ W0 | ⬜ pending |
| 03-03-03 | 03 | 2 | ALP-02 | T-03-05, T-03-06 / V14 | `dynamic_jz.onnx` Opset 17 loads `weights_only=True`, passes `onnx.checker`, and matches PyTorch within `< 1e-5` | parity | `.venv/bin/pytest tests/test_dynamic_onnx_export.py -v` | ❌ W0 | ⬜ pending |
| 03-04-01 | 04 | 2 | BUF-02, BUF-03, D-10 | T-03-07, T-03-08 / V14 | `FingerspellingBuffer`, `DecoderControls`, and `ErrorBoundary` enforce `03-UI-SPEC.md` and JSX text escaping | component | `npm --prefix frontend test -- -t "FingerspellingBuffer" --run` | ❌ W0 | ⬜ pending |
| 03-04-02 | 04 | 2 | BUF-02, D-09, D-10 | T-03-07 / V14 | `LiveAlphabetCard` & `LatencyBadge` enforce Standby guard, permanent `h-2` bars, dynamic `J`/`Z` badge, and FPS readout | component | `npm --prefix frontend test -- -t "LiveAlphabetCard" --run` | ✅ | ⬜ pending |
| 03-04-03 | 04 | 2 | D-10 | — | `SensitivitySlider` enforces `4px` spacing and filled `#4f46e5` active track with `Reset Sensitivity Threshold` | component | `npm --prefix frontend test -- -t "SensitivityControls" --run` | ✅ | ⬜ pending |
| 03-05-01 | 05 | 3 | ALP-02 | T-03-09, T-03-10 / V5 | `inference.worker.ts` validates optional `handAnchors`, arbitrates `J`/`Z` override, and flushes ring buffer | unit | `npm --prefix frontend test -- -t "inference.worker|alphabetClassifier" --run` | ✅ | ⬜ pending |
| 03-05-02 | 05 | 3 | ALP-02, D-09, D-10 | T-03-10 / V8 | `useAlphabetClassifier` forwards `handAnchors`, dispatches `RESET_TRAJECTORY`, and resets state on `enabled=false` | unit | `npm --prefix frontend test -- -t "useAlphabetClassifier" --run` | ✅ | ⬜ pending |
| 03-06-01 | 06 | 4 | D-09, D-10 | T-03-11 / V14 | `CameraFeed` Standby overlay, `StatusAlerts` MediaPipe error surfacing, and `DeviceSelector` `03-UI-SPEC.md` copy | component | `npm --prefix frontend test -- -t "CameraFeed|DeviceSelector|StatusAlerts" --run` | ✅ | ⬜ pending |
| 03-06-02 | 06 | 4 | BUF-02, BUF-03, D-10 | T-03-11 / V14 | `App.tsx` & `main.tsx` integrate `ErrorBoundary`, buffer, controls, `landmarkerError`, and audit layout polish | integration | `npm --prefix frontend test -- -t "Dashboard Integration|LiveAlphabetCard|FingerspellingBuffer" --run` | ✅ | ⬜ pending |
| 03-06-03 | 06 | 4 | ALP-02, BUF-01, BUF-02, BUF-03 | T-03-12 / V8 | `privacy.test.ts` scans all Phase 3 frontend modules and full Python/Vitest/Vite build passes | integration/privacy | `.venv/bin/pytest && npm test && npm --prefix frontend run build` | ✅ | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/fixtures/trajectory_golden.json` — golden 140-float `(24, 140)` sequence parity test vectors
- [ ] `tests/test_trajectory_parity.py` — Pytest 140-float trajectory math + mirroring invariance tests
- [ ] `tests/test_dynamic_model.py` — `DynamicJZGRU` tensor shape, gradient, and synthetic bootstrap evaluation tests
- [ ] `tests/test_dynamic_onnx_export.py` — `dynamic_jz.onnx` Opset 17 check & `< 1e-5` ORT parity tests
- [ ] `frontend/src/features/__tests__/trajectory.test.ts` — TS `TrajectoryRingBuffer` & golden vector parity tests
- [ ] `frontend/src/features/__tests__/sequenceDecoder.test.ts` — Speed presets, majority voting, repeat lock, lateral bounce, J/Z instant commit & `'I'`/`'D'` suppression tests
- [ ] `frontend/src/features/__tests__/bufferControls.test.ts` — Buffer actions, inline clear confirmation state, and `activeElement` keyboard focus guard tests
- [ ] `frontend/src/__tests__/FingerspellingBuffer.test.tsx` — Buffer rendering, ghost preview, commit pulse, pause badge, edit `<textarea>`, and `ErrorBoundary` fallback tests

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Guided webcam dynamic J/Z landmark capture & fine-tuning | ALP-02 (`D-01`, `D-02`) | Requires physical webcam `/dev/video0` & live human motion strokes outside sandbox | Run `.venv/bin/python scripts/record_dynamic_letters.py` on host, record J/Z/Non-Dynamic landmark clips, re-run training/export, and verify live recognition |
| Real-time dynamic J & Z stroke recognition & `'I'`/`'D'` suppression | ALP-02 (`D-03`, `D-04`) | Evaluates real human motion dynamics in browser MediaPipe + WASM worker | Trace `J` and `Z` in front of webcam; confirm immediate `'J'`/`'Z'` commit without extra `'I'`/`'D'` insertion |
| Balanced dwell word spelling & double-letter lateral bounce | BUF-01, BUF-02 (`D-05`–`D-08`) | Validates physical hold cadence, candidate ghost preview, commit highlight/audio, and `"HELLO"` / `"LOOK"` repeat gesture | Hold static letters (`"HELLO"`, `"JAZZ"`, `"ZOO"`); verify single commit per pose, ghost cursor preview, and repeat unlock via release or lateral slide |
| Interactive buffer controls, shortcuts & camera-stop Standby reset | BUF-03, D-09, D-10 | End-to-end browser keyboard focus, audio cue, MediaPipe error banner, and mobile/desktop viewport responsiveness | Test Space/Backspace/Clear/Pause buttons & keys, direct `<textarea>` editing, camera OFF Standby reset keeping `bufferText`, and 375px/768px/1280px layouts |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 5s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
