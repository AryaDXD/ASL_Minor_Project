# Phase 2: Static Alphabet Modeling & CPU Browser Inference - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-25  
**Phase:** 2-Static Alphabet Modeling & CPU Browser Inference  
**Areas discussed:** Training Data Strategy & Extraction, Idle & Ambiguity Handling, Prediction Display & Visual Feedback, Inference Worker & Frame Rate Throttling  

---

## Training Data Strategy & Extraction

| Option | Description | Selected |
|--------|-------------|----------|
| Full 24 static letters + 'nothing' as Idle (25 classes) | Excludes J & Z (deferred to Phase 3 temporal trajectory modeling) and uses 'nothing' for background rejection | ✓ |
| All 26 letters (A–Z) + 'nothing' | Train static approximations for J and Z despite motion requirement | |
| Only 24 static letters without 'nothing' | Rely strictly on softmax probability thresholding for idle detection | |

**User's choice:** Full 24 static letters + 'nothing' as Idle (25 classes total).  
**Notes:** J and Z require temporal motion strokes and will be modeled in Phase 3.

---

## Landmark Extraction Volume

| Option | Description | Selected |
|--------|-------------|----------|
| Balanced 1,000 samples per class (~25,000 total) | Fast extraction (under 2 minutes) with ample landmark variance | |
| Full dataset (~3,000 per class, ~75,000 total) | Maximum sample coverage utilizing multi-core parallel extraction | |
| You decide | Optimize sample size during extraction script benchmarking based on class landmark detection rates | ✓ |

**User's choice:** You decide (Agent discretion).  
**Notes:** Benchmarked dynamically during offline extraction script execution.

---

## Left/Right Hand Invariance

| Option | Description | Selected |
|--------|-------------|----------|
| Symmetric Hand Invariance Augmentation | Automatically mirror normalized landmarks during dataset preparation so model recognizes either Left (Slot 0) or Right (Slot 1) hand without restriction | ✓ |
| Client-side Slot Mirroring | Model trained strictly on Right Hand; frontend mirrors coordinates to Slot 1 before inference | |
| Right-hand only | Restrict Phase 2 alphabet recognition to the signer's right hand | |

**User's choice:** Symmetric Hand Invariance Augmentation.  
**Notes:** Dataset augmentation generates symmetric variations for both Slot 0 and Slot 1.

---

## Confidence Threshold & Idle Handling

| Option | Description | Selected |
|--------|-------------|----------|
| Dynamic Threshold (Default 0.70 with UI Sensitivity Slider) | Rejects predictions below 70% as Idle/Uncertain, with user-adjustable range (0.50 to 0.90) | ✓ |
| Strict Fixed Threshold (0.70) | Hard rejection under 0.70 per ALP-03 requirement without slider | |
| Two-Tier Confidence | Visually separates high-certainty vs tentative letter poses | |

**User's choice:** Dynamic Threshold (Default 0.70 with UI Sensitivity Slider).  
**Notes:** Meets ALP-03 while accommodating different camera sensors and lighting environments.

---

## No-Hand Hardware Bypass

| Option | Description | Selected |
|--------|-------------|----------|
| Zero-Presence Hardware Bypass | Skip ONNX inference entirely when both presence flags are 0.0, immediately emitting Idle | ✓ |
| Always Run Inference | Always evaluate the 128-float tensor through ONNX Runtime Web regardless of presence | |
| You decide | Choose the most efficient approach for browser CPU inference | |

**User's choice:** Zero-Presence Hardware Bypass.  
**Notes:** Saves 100% CPU inference compute when user hands are lowered or out of frame.

---

## Prediction Display & Visual Feedback

| Option | Description | Selected |
|--------|-------------|----------|
| Prominent Letter Card + Top-3 Runner-ups | Displays large predicted letter, dynamic confidence bar (emerald/cyan/amber), and top-3 candidate probabilities (e.g., A 92%, S 5%, E 2%) | ✓ |
| Letter Card Only (No Runner-ups) | Clean display showing only the winning letter and confidence bar | |
| Floating HUD Overlay on Camera Feed | Renders predicted letter directly in a semi-transparent HUD badge over the video | |

**User's choice:** Prominent Letter Card + Top-3 Runner-ups.  
**Notes:** Provides explainability and feedback for closely-spaced handshapes.

---

## Dashboard Placement

| Option | Description | Selected |
|--------|-------------|----------|
| Top of Right Column (Above Inspector) | Positions the Letter Recognition Card prominently at the top right, with the technical Normalization Inspector collapsible underneath | ✓ |
| Full-width Banner Below Camera | Places the Letter Card directly below the camera viewport spanning the left column | |
| Split Right Column Side-by-Side | Places Letter Card and Inspector side-by-side in dual sub-columns | |

**User's choice:** Top of Right Column (Above Inspector).  
**Notes:** Aligns primary recognition output directly beside the camera preview.

---

## Web Worker Queue Strategy

| Option | Description | Selected |
|--------|-------------|----------|
| Non-blocking Drop-frame Strategy (Zero Lag) | Worker evaluates the latest frame; drops intermediate frames if computing to guarantee real-time immediacy (<10ms lag) | ✓ |
| Throttled Fixed Cadence (~20-25 FPS timer) | Runs inference at a fixed tick rate decoupled from camera frame rate | |
| Lockstep Blocking | Sends every single video frame sequentially (risks input queuing) | |

**User's choice:** Non-blocking Drop-frame Strategy (Zero Lag).  
**Notes:** Prevents latency queue buildup in browser Web Workers.

---

## Performance Telemetry Display

| Option | Description | Selected |
|--------|-------------|----------|
| Live Telemetry Badge | Display real-time CPU latency (ms) and inference FPS directly in the UI header/card | ✓ |
| Console-Only Telemetry | Log latency and FPS benchmarks to browser console for developer inspection | |
| You decide | Place subtle latency indicator in the inspector panel | |

**User's choice:** Live Telemetry Badge.  
**Notes:** Proves academic BTech requirement of sub-10ms CPU inference in WASM.

---

## the agent's Discretion

- Exact MLP hidden layer architectures ([256, 128] vs [128, 64]) based on validation loss and ONNX WASM execution speed.
- Batch size and worker count in landmark extraction script.
- Specific sensitivity slider styling and tooltip wording.

## Deferred Ideas

- Temporal trajectory modeling for dynamic letters J and Z (deferred to Phase 3).
- Debounced majority voting and editable word buffer (deferred to Phase 3).
- WLASL100 isolated sign vocabulary (deferred to Phase 4).
