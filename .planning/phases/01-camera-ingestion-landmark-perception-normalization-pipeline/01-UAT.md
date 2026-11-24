---
status: testing
phase: 01-camera-ingestion-landmark-perception-normalization-pipeline
source: [01-VERIFICATION.md]
started: 2026-11-24T15:47:00Z
updated: 2026-11-24T15:47:00Z
---

## Current Test

number: 1
name: Physical Webcam Access & Live Mirrored Preview
expected: |
  Open http://localhost:5173 in a browser with a webcam, click 'Start Feed', and grant camera permissions. Live video preview activates and is horizontally mirrored so the right hand appears on the right side of the screen like a mirror; status badge reads 'Camera Live'.
awaiting: user response

## Tests

### 1. Physical Webcam Access & Live Mirrored Preview
expected: Open http://localhost:5173 in a browser with a webcam, click 'Start Feed', and grant camera permissions. Live video preview activates and is horizontally mirrored so the right hand appears on the right side of the screen like a mirror; status badge reads 'Camera Live'.
result: [pending]

### 2. Real-Time 3D Skeleton Canvas Overlay Fluidity
expected: Hold one or two hands in front of the active camera and move fingers; click 'Skeleton On / Skeleton Off' toggle button. Real-time 21-joint skeleton overlay (emerald for right hand, cyan for left hand) tracks fingers smoothly over video preview without lag; clicking toggle hides and restores the canvas skeleton.
result: [pending]

### 3. Camera Device Switching & Framing Alerts
expected: Select a different video device from the camera dropdown selector, and then move a hand towards the extreme edge of the video frame. Stream seamlessly restarts with the selected device; moving hand near frame border displays amber non-blocking badge: 'Hand near frame edge — keep hands centered for recognition'.
result: [pending]

### 4. Live Normalization Inspector Verification
expected: Observe the Live Normalization Inspector panel on the right side while signing. Hand presence indicators flip between 'Present [1.0]' and 'Absent [0.0]' per hand; rigid palm denominator d_palm displays non-zero values, and wrist origin displays [0.000, 0.000, 0.000].
result: [pending]

## Summary

total: 4
passed: 0
issues: 0
pending: 4
skipped: 0
blocked: 0

## Gaps
