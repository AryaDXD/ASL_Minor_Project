---
status: complete
phase: 04-isolated-vocabulary-recognition
source: [04-VERIFICATION.md]
started: 2026-12-10T10:42:00Z
updated: 2026-12-10T20:41:00Z
---

## Current Test

[testing complete]

## Tests

### 1. Live webcam Push-to-Sign recording, mode switching, and gloss classification in browser
expected: Starting the camera, switching to Vocabulary mode via ModeSwitcher (preserving any existing Fingerspelling buffer text), holding Spacebar or Hold to Sign while signing, and releasing classifies the clip via WASM inference.worker.ts, displaying either a WLASL100 gloss with confidence bar + Top-3 runner-ups + LatencyBadge or an Unknown / Other badge with reason.
result: pass
notes: Initial UAT caught Spacebar blocked when a UI button had focus (fixed in 2a29bf6). Re-tested and confirmed Spacebar Push-to-Sign, mode switching, Fingerspelling buffer preservation, and real WLASL100 ONNX classification work.

### 2. Out-of-vocabulary / short clip / no-hand Unknown / Other visual feedback and Vocab Sensitivity slider tuning
expected: Tapping Spacebar briefly (< 0.2s), signing without hands in frame, or performing an untrained resting motion renders the amber Unknown / Other badge with the specific human-readable reason from 04-UI-SPEC.md without appending to Recent Glosses; adjusting Vocab Sensitivity (35%–85%) updates the acceptance threshold.
result: pass
notes: Confirmed amber Unknown / Other alert and live updates when no hands are in frame or on low-confidence/OOD motions.

## Summary

total: 2
passed: 2
issues: 0
pending: 0
skipped: 0
blocked: 0

## Gaps
