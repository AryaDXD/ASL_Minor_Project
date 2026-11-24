# Phase 1: Camera Ingestion, Landmark Perception & Normalization Pipeline - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-24  
**Phase:** 1-Camera Ingestion, Landmark Perception & Normalization Pipeline  
**Areas discussed:** Normalization Schema & Feature Layout, Parity Testing Rig Design  

---

## Normalization Schema & Feature Layout

| Option | Description | Selected |
|--------|-------------|----------|
| Interleaved: [x0, y0, z0, x1, y1, z1, ..., x20, y20, z20] | Standard 3D landmark array format, intuitive for joint-level math | ✓ |
| Planar: [x0..x20, y0..y20, z0..z20] | Spatial coordinates grouped by axis | |
| You decide | Use standard MediaPipe default flatten format | |

**User's choice:** Interleaved: [x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]  
**Notes:** Chosen for standard joint-level mathematical representation.

---

| Option | Description | Selected |
|--------|-------------|----------|
| Fixed Left-Right Slots: Slot 0 = Left hand, Slot 1 = Right hand (128 floats total) | 63 coordinates + 1 presence flag per hand | ✓ |
| Dominant-First Slots: Slot 0 = Primary hand, Slot 1 = Secondary hand | Requires explicit handedness label feature per slot | |
| You decide | Choose the cleanest layout for downstream PyTorch models | |

**User's choice:** Fixed Left-Right Slots: Slot 0 = Left hand, Slot 1 = Right hand  
**Notes:** Predictable, fixed tensor indices simplify downstream model layers and masking.

---

| Option | Description | Selected |
|--------|-------------|----------|
| Zero-filled coordinates + binary presence flag (0.0 absent, 1.0 present) | Standard for neural input masks | ✓ |
| Center-at-origin (0.0) without explicit flag | Relies on weights learning zero-vector pattern | |
| You decide | Follow robust deep learning masking conventions | |

**User's choice:** Zero-filled coordinates + binary presence flag (0.0 absent, 1.0 present)  
**Notes:** Prevents false origin coordinates from corrupting representation.

---

| Option | Description | Selected |
|--------|-------------|----------|
| Rigid Anatomical Palm Distance: Euclidean distance from Wrist (0) to Middle MCP (9) | Invariant to gestures and fist poses | ✓ |
| Bounding Box Max Dimension: max(width, height) of hand keypoints | Varies when fingers open/close | |
| You decide | Follow research recommendations to avoid palm distortion | |

**User's choice:** Rigid Anatomical Palm Distance: Euclidean distance from Wrist (0) to Middle MCP (9)  
**Notes:** Protects against scale distortion when fingers close into fists.

---

## Parity Testing Rig Design

| Option | Description | Selected |
|--------|-------------|----------|
| Standalone JSON fixture in tests/fixtures/normalization_golden.json | Raw inputs and expected normalized float arrays read by both Pytest and Vitest | ✓ |
| Dynamically generated synthetic fixtures | Python script generates vectors on-the-fly and pipes to Vitest | |
| You decide | Follow industry-standard cross-language test fixture patterns | |

**User's choice:** Standalone JSON fixture in tests/fixtures/normalization_golden.json  
**Notes:** Direct, verifiable ground-truth artifact shared between languages.

---

| Option | Description | Selected |
|--------|-------------|----------|
| Strict 1e-5 float32 tolerance | Guarantees mathematical identity while allowing platform IEEE-754 float precision variations | ✓ |
| Loose 1e-3 tolerance | Accommodates minor floating-point differences | |
| You decide | Calibrate to standard float32 precision limits | |

**User's choice:** Strict 1e-5 float32 tolerance  
**Notes:** High precision guarantees no training-serving distribution skew.

---

| Option | Description | Selected |
|--------|-------------|----------|
| Comprehensive Edge Cases: 1 hand (left/right only), 2 hands, 0 hands, extreme clenching, and scale variations | Robust verification across all conditions | ✓ |
| Basic Typical Cases: 3 typical two-handed frames from sample footage | Minimal verification | |
| You decide | Cover standard edge cases necessary to prevent runtime crashes | |

**User's choice:** Comprehensive Edge Cases  
**Notes:** Ensures all presence flag combinations and scaling conditions are tested.

---

| Option | Description | Selected |
|--------|-------------|----------|
| Unified script command (e.g. npm run test:parity) | Runs both Python pytest and web Vitest parity suites in sequence | ✓ |
| Separate test suites run independently in their respective directories | Decoupled execution | |
| You decide | Structure cleanly for ease of developer execution | |

**User's choice:** Unified script command (e.g. npm run test:parity)  
**Notes:** One-command verification for rapid CI and local development.

---

## the agent's Discretion

- UI design and component layout of the camera preview and controls bar.
- Skeleton overlay joint rendering style (colors, line width).
- Visual warning toast/badge design for framing and lighting indicators.

## Deferred Ideas

None — all discussed items remained within Phase 1 boundary.
