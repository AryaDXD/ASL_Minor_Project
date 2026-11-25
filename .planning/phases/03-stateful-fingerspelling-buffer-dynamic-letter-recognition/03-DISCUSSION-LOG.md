# Phase 3: Stateful Fingerspelling Buffer & Dynamic Letter Recognition - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-25
**Phase:** 03-stateful-fingerspelling-buffer-dynamic-letter-recognition
**Areas discussed:** Dynamic J & Z trajectory sourcing and detection, Letter commit timing, candidate preview, and double letters, Phase 2 carry-forward polish

---

## Gray Area Selection

User selected 3 of 4 proposed focus areas:
- Dynamic J & Z trajectory sourcing and detection (selected)
- Letter commit timing, candidate preview, and double letters (selected)
- Phase 2 carry-forward polish (selected)
- Fingerspelling text buffer layout, editing controls, and Pause/keyboard shortcuts (unselected — left to `BUF-03` planning defaults)

---

## Dynamic J & Z trajectory sourcing and detection

### Q1: Trajectory Data Sourcing (since current dataset only has static photos for J and Z)

| Option | Description | Selected |
|--------|-------------|----------|
| Webcam landmark clip recorder + synthetic speed/scale augmentation | Capture authentic webcam motion clips with speed/scale/mirror augmentation | ✓ |
| Purely synthetic 3D trajectories generated from static I and D landmarks | Synthesize J/Z paths purely in 3D landmark space offline | |
| Rule-based fingertip stroke matcher (no trained dynamic model) | Geometric/DTW fingertip stroke matching without training | |
| You decide | Defer sourcing strategy to planner | |

**User's choice:** Webcam landmark clip recorder + synthetic speed/scale augmentation
**Notes:** Addresses the verified gap that `dataset/ASL_Alphabet_Dataset/asl_alphabet_train/` only contains static photographs for `J` and `Z`.

### Q2: Static vs Dynamic Arbitration

| Option | Description | Selected |
|--------|-------------|----------|
| Parallel rolling window classifier outputs J, Z, or Non-Dynamic and overrides static predictions when confident | Dual-path model evaluating a rolling sequence window alongside the static MLP | ✓ |
| Velocity-gated trigger: run J/Z detector only when fingertip motion crosses a speed threshold | Only invoke dynamic classification above a speed cutoff | |
| Strict pose precondition: only check J right after holding I, and Z right after holding D | Gate dynamic detection on preceding static hold | |
| You decide | Defer arbitration rule | |

**User's choice:** Parallel rolling window classifier outputs J, Z, or Non-Dynamic and overrides static predictions when confident
**Notes:** Ensures static `'I'` and `'D'` poses cannot trigger `'J'` or `'Z'` without a matching trajectory window classifying above `Non-Dynamic`.

### Q3: Capture Workflow During Build & Verification

| Option | Description | Selected |
|--------|-------------|----------|
| Ship webcam capture tool + synthetic bootstrap first so pipeline runs end-to-end, then fine-tune on your live takes at a checkpoint | Build capture tool + synthetic bootstrap for immediate runnable/testable E2E pipeline, with live recording checkpoint to fine-tune | ✓ |
| Record real J/Z, static I/D, and transition clips first via a guided capture tool before training | Pause upfront to record live clips before initial training | |
| Synthesize varied biomechanical trajectories from static landmarks + webcam calibration without manual recording | Avoid manual clip recording entirely | |
| You decide | Defer capture workflow | |

**User's choice:** Ship webcam capture tool + synthetic bootstrap first so pipeline runs end-to-end, then fine-tune on your live takes at a checkpoint
**Notes:** Prevents Phase 3 planning/execution from blocking before webcam data is recorded while ensuring real live-camera fidelity.

### Q4: Stroke Completion & Adjacent Static Suppression

| Option | Description | Selected |
|--------|-------------|----------|
| Register J/Z immediately when the stroke completes and suppress adjacent static I/D predictions during cooldown | Commit upon completed trajectory and suppress entry/exit static pose echoes during cooldown | ✓ |
| Require holding the final end pose briefly like static letters before registering J/Z | Force static end-pose dwell after completing stroke | |
| You decide | Defer stroke completion behavior | |

**User's choice:** Register J/Z immediately when the stroke completes and suppress adjacent static I/D predictions during cooldown
**Notes:** Natural signing rhythm without forcing a stationary hold at the tip of `J` or `Z`.

---

## Letter commit timing, candidate preview, and double letters

### Q1: Static Hold Duration

| Option | Description | Selected |
|--------|-------------|----------|
| Balanced hold (~350-400ms steady pose + majority vote) as default, with optional speed preset | Medium default hold with configurable speed option | ✓ |
| Fast capture (~200-250ms) for quick signing | Aggressive short dwell | |
| Deliberate capture (~600-750ms) to minimize stray letters | Conservative slow dwell | |
| You decide | Defer timing defaults | |

**User's choice:** Balanced hold (~350-400ms steady pose + majority vote) as default, with optional speed preset

### Q2: Double Letters (e.g., LL in HELLO, OO in LOOK)

| Option | Description | Selected |
|--------|-------------|----------|
| Brief release OR subtle lateral slide/bounce after cooldown triggers a repeat (holding still never repeats) | Support natural ASL bounce/slide or explicit gap while eliminating static hold repeats | ✓ |
| Strict release required: drop out of the sign to idle/transition before repeating the same letter | Require dropping out of handshape between identical letters | |
| Long-hold auto-repeat: holding the same sign past ~1.2s emits the letter again | Timed key-repeat style emission on hold | |
| You decide | Defer repeat mechanics | |

**User's choice:** Brief release OR subtle lateral slide/bounce after cooldown triggers a repeat (holding still never repeats)

### Q3: Real-Time Candidate Preview (`BUF-02`)

| Option | Description | Selected |
|--------|-------------|----------|
| Hold-progress indicator on LiveAlphabetCard plus muted ghost preview at the buffer cursor | Dual candidate visibility on card progress indicator and buffer cursor | ✓ |
| Hold-progress indicator on LiveAlphabetCard only (text buffer shows committed letters only) | Keep buffer strictly committed characters | |
| Ghost character preview inside the text buffer cursor only | Preview inline in buffer only | |
| You decide | Defer preview UI | |

**User's choice:** Hold-progress indicator on LiveAlphabetCard plus muted ghost preview at the buffer cursor

### Q4: Commit Confirmation Cue

| Option | Description | Selected |
|--------|-------------|----------|
| Brief visual highlight pulse on commit, silent by default with an optional subtle sound toggle | Visual pulse default with opt-in subtle audio feedback | ✓ |
| Visual highlight pulse only (never play sound) | Visual-only strictly | |
| Visual highlight pulse plus subtle audio chime enabled by default | Opt-out sound by default | |
| You decide | Defer confirmation cue | |

**User's choice:** Brief visual highlight pulse on commit, silent by default with an optional subtle sound toggle

---

## Phase 2 carry-forward polish

### Q1: Camera-Stop Standby Reset

| Option | Description | Selected |
|--------|-------------|----------|
| Reset live recognition (confidence, runner-ups, dwell progress, and dynamic trajectory buffer) to Standby — keep spelled text intact | Clean recognition reset on stop while preserving user's spelled buffer | ✓ |
| Reset everything including clearing the spelled text buffer whenever the camera stops | Wipe spelled text on camera stop | |
| Keep the last live prediction metrics visible alongside Camera Standby | Leave last frame metrics shown | |
| You decide | Defer standby reset behavior | |

**User's choice:** Reset live recognition (confidence, runner-ups, dwell progress, and dynamic trajectory buffer) to Standby — keep spelled text intact

### Q2: Remaining Phase 2 UI Audit Scope (`02-UI-REVIEW.md`)

| Option | Description | Selected |
|--------|-------------|----------|
| Bundle functional & layout fixes + drop internal labels (card layout shift, mobile wrapping, ErrorBoundary, surface MediaPipe errors, remove 'Phase 02'/'LND-02' headers) | Address priority behavioral, layout, error-handling, and jargon findings cleanly | ✓ |
| Minimal fix only: just Standby reset on camera stop and MediaPipe error surfacing | Touch minimal bug fixes only | |
| Full UI audit pass: fix functional issues plus unify all typography sizes, spacing grid, and accent tokens across the app | Full cosmetic design-system refactor | |
| You decide | Defer polish scope | |

**User's choice:** Bundle functional & layout fixes + drop internal labels (card layout shift, mobile wrapping, ErrorBoundary, surface MediaPipe errors, remove 'Phase 02'/'LND-02' headers)

---

## the agent's Discretion

- Fingerspelling text buffer layout, exact button arrangement (`SPACE`, `BACKSPACE`, `CLEAR`, `PAUSE`), keyboard shortcut mappings, temporal model architecture/window (`T × F`), lateral bounce threshold calibration, and optional `02-UI-REVIEW.md` cosmetic alignment on touched components.

## Deferred Ideas

None — discussion remained within Phase 3 boundaries; Phases 4–6 items remain deferred to their scheduled phases.
