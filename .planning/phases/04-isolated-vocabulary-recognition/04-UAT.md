---
status: testing
phase: 04-isolated-vocabulary-recognition
source: [04-VERIFICATION.md]
started: 2026-12-10T10:42:00Z
updated: 2026-12-10T10:42:00Z
---

## Current Test

number: 1
name: Live webcam Push-to-Sign recording, mode switching, and gloss classification in browser
expected: |
  Starting the camera, switching to Vocabulary mode via ModeSwitcher (preserving any existing Fingerspelling buffer text), holding Spacebar or Hold to Sign while signing, and releasing classifies the clip via WASM inference.worker.ts, displaying either a WLASL100 gloss with confidence bar + Top-3 runner-ups + LatencyBadge or an Unknown / Other badge with reason.
awaiting: user response

## Tests

### 1. Live webcam Push-to-Sign recording, mode switching, and gloss classification in browser
expected: Starting the camera, switching to Vocabulary mode via ModeSwitcher (preserving any existing Fingerspelling buffer text), holding Spacebar or Hold to Sign while signing, and releasing classifies the clip via WASM inference.worker.ts, displaying either a WLASL100 gloss with confidence bar + Top-3 runner-ups + LatencyBadge or an Unknown / Other badge with reason. (Note: wlasl100_classifier.onnx currently uses --bootstrap-synthetic weights per D-01 until real dataset/WLASL100/ videos are trained.)
result: [pending]

### 2. Out-of-vocabulary / short clip / no-hand Unknown / Other visual feedback and Vocab Sensitivity slider tuning
expected: Tapping Spacebar briefly (< 0.2s), signing without hands in frame, or performing an untrained resting motion renders the amber Unknown / Other badge with the specific human-readable reason from 04-UI-SPEC.md without appending to Recent Glosses; adjusting Vocab Sensitivity (35%–85%) updates the acceptance threshold.
result: [pending]

## Summary

total: 2
passed: 0
issues: 0
pending: 2
skipped: 0
blocked: 0

## Gaps
