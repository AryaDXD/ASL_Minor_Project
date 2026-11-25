---
status: pending
phase: 02-static-alphabet-modeling-cpu-browser-inference
source: [02-VERIFICATION.md]
started: 2026-11-25T07:15:00Z
updated: 2026-11-25T07:15:00Z
---

## Current Test

number: 1
name: Physical Webcam Static ASL Alphabet Signing
expected: |
  Open http://localhost:5173 with camera active, hold static ASL letters (e.g. 'A', 'B', 'C', 'L', 'V', 'Y') in front of the lens. Large 48px glyph instantly displays the corresponding letter; confidence bar shows emerald (>= 85%) or cyan (70-84%); top-3 runner-up candidate predictions update smoothly.
awaiting: user_response

## Tests

### 1. Physical Webcam Static ASL Alphabet Signing
expected: Open http://localhost:5173 with camera active, hold static ASL letters (e.g. 'A', 'B', 'C', 'L', 'V', 'Y') in front of the lens. Large 48px glyph instantly displays the corresponding letter; confidence bar shows emerald (>= 85%) or cyan (70-84%); top-3 runner-up candidate predictions update smoothly.
result: pending
notes: Awaiting interactive user signing in front of live camera.

### 2. Zero-Presence Idle and Rest Hand Transitions
expected: Lower hands out of camera view or rest hands flat on desk. LiveAlphabetCard immediately displays 'IDLE' with subtext 'Position hand in camera frame'; CPU latency reads '0.0ms'; no false letters are emitted.
result: pending
notes: Awaiting user confirmation of zero-presence hardware bypass.

### 3. Ambiguity and Sub-Threshold Uncertain State
expected: Form a loose, transitional, or ambiguous handshape between two letters (e.g., halfway between 'A' and 'S'). When confidence is below the sensitivity threshold, the display glyph changes to an amber 'UNCERTAIN' badge ('Handshape confidence below threshold') with runner-up probabilities visible.
result: pending
notes: Awaiting user confirmation of sub-threshold uncertain handling.

### 4. Interactive Sensitivity Threshold Slider Adjustment
expected: Drag the sensitivity slider from 70% down to 55%, then up to 85%, and click the reset button. Lowering sensitivity allows slightly looser handshapes to classify; raising sensitivity requires stricter handshapes; clicking the reset button snaps back to 70%.
result: pending
notes: Awaiting user testing of sensitivity slider and reset button.

### 5. CPU WASM Latency & FPS Performance
expected: Continuously move and change handshapes while watching the CPU telemetry badge in the card header. Telemetry badge displays CPU WASM latency <= 5-10ms; video preview and skeleton overlay remain fluid (>= 20-30 FPS) with zero UI stutter or event queue lag.
result: pending
notes: Awaiting confirmation of smooth rendering and sub-10ms latency telemetry.

## Summary

total: 5
passed: 0
issues: 0
pending: 5
skipped: 0
blocked: 0

## Gaps
