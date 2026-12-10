# Phase 4: Isolated Vocabulary Recognition - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-10
**Phase:** 04-isolated-vocabulary-recognition
**Areas discussed:** WLASL100 dataset acquisition & bootstrap, Mode switching & workspace layout, Push-to-Sign recording & Unknown rejection UX, Gloss result & candidate display

---

## WLASL100 dataset acquisition & bootstrap

### Question 1: How should Phase 4 handle WLASL100 dataset availability?

| Option | Description | Selected |
|--------|-------------|----------|
| Build ingestion + synthetic smoke-test bootstrap first | Ship the WLASL100 extractor/trainer for standard dataset/WLASL100/ plus a --bootstrap-synthetic mode (like Phase 3 J/Z) so the pipeline and UI work end-to-end immediately, then train real weights once videos are placed | ✓ |
| I have a local WLASL100 archive/folder ready | Point Phase 4 directly to a local path on this machine for real training right away | |
| Include an automated download helper | Add a script to fetch WLASL100 (e.g. from Kaggle/YouTube) in addition to extraction and training | |

**User's choice:** Build ingestion + synthetic smoke-test bootstrap first (Recommended)
**Notes:** Matches Phase 3's `D-02` pattern so tests and browser UI work immediately offline.

### Question 2: How should out-of-vocabulary / Unknown rejection (SGN-03) be modeled?

| Option | Description | Selected |
|--------|-------------|----------|
| Post-hoc confidence + entropy gating on 100 classes | Train 100 WLASL glosses cleanly, then calibrate Unknown/Other thresholds using held-out non-WLASL/resting motions (and Phase 3 static/random clips) | ✓ |
| Train a 101st 'Unknown' class alongside WLASL100 | Explicitly include negative/background clips as class 100 in the model output | |
| You decide | Pick whichever approach gives cleaner Macro-F1 and OOD rejection | |

**User's choice:** Post-hoc confidence + entropy gating on 100 classes (Recommended)
**Notes:** Keeps the 100-class WLASL vocabulary output clean and allows user-tunable sensitivity.

---

## Mode switching & workspace layout

### Question 1: How should Fingerspelling and Vocabulary modes coexist in the UI?

| Option | Description | Selected |
|--------|-------------|----------|
| Explicit Mode Switcher (Fingerspelling \| Vocabulary) | Segmented toggle in the right sidebar/header; Fingerspelling keeps Spacebar as INSERT_SPACE, Vocabulary binds Spacebar to Push-to-Sign and swaps the live card + controls | ✓ |
| Always-on side-by-side | Show both Fingerspelling and Vocabulary panels simultaneously without a mode toggle | |
| Mode Switcher with shared text buffer | Toggle modes, and have recognized vocabulary glosses append directly into the same FingerspellingBuffer text area | |

**User's choice:** Explicit Mode Switcher (Fingerspelling | Vocabulary) (Recommended)
**Notes:** Avoids Spacebar collision with `bufferControls.ts` (`INSERT_SPACE`).

### Question 2: What should happen to state when switching between Fingerspelling and Vocabulary modes?

| Option | Description | Selected |
|--------|-------------|----------|
| Preserve fingerspelling buffer & default to Fingerspelling on load | Switching to Vocabulary pauses/hides the fingerspelling buffer without clearing its text, and cancels any active Push-to-Sign recording if switching back | ✓ |
| Clear active mode state on switch | Reset fingerspelling buffer and vocabulary results whenever switching modes | |
| You decide | Pick the cleanest state transition behavior | |

**User's choice:** Preserve fingerspelling buffer & default to Fingerspelling on load (Recommended)
**Notes:** Consistent with Phase 3 camera-stop buffer preservation (`D-09`).

---

## Push-to-Sign recording & Unknown rejection UX

### Question 1: How should the Push-to-Sign recording trigger behave?

| Option | Description | Selected |
|--------|-------------|----------|
| Hold-to-Sign (with Spacebar or pointer press-and-hold) | Hold to record landmarks, release to classify immediately; auto-stops at a 4s max cap and rejects clips < 0.2s (~6 frames) as too short | ✓ |
| Click-to-Start / Click-to-Stop toggle | Press once to start recording, press again to stop and classify | |
| Support both Hold-to-Sign (Spacebar/press) and optional Toggle lock | Default to Hold-to-Sign, with a small toggle option for hands-free/one-handed signing | |

**User's choice:** Hold-to-Sign (with Spacebar or pointer press-and-hold) (Recommended)
**Notes:** Enforces bounded clip length (`6–120` frames) and clean release classification.

### Question 2: How should Unknown/Other rejection and threshold tuning work in the UI?

| Option | Description | Selected |
|--------|-------------|----------|
| Distinct 'Unknown / Other' badge + sensitivity slider | Show a clear muted/amber 'Unknown / Other' state with reason (e.g., low confidence, high ambiguity, or no hands detected), plus a Vocabulary confidence threshold slider like SensitivitySlider | ✓ |
| Fixed calibrated threshold without a slider | Use the calibrated MSP/entropy thresholds from training without exposing a user slider | |
| Show raw top guess with an 'Uncertain' warning | Still display the top WLASL gloss in muted text alongside 'Unknown/Other' | |

**User's choice:** Distinct 'Unknown / Other' badge + sensitivity slider (Recommended)
**Notes:** Reuses the `SensitivitySlider` UX pattern from `LiveAlphabetCard`.

---

## Gloss result & candidate display

### Question 1: What should the Vocabulary result card display after a Push-to-Sign clip completes?

| Option | Description | Selected |
|--------|-------------|----------|
| Top gloss + Top-3 runner-ups + recent gloss chips | Display the predicted gloss, confidence bar, latency badge, top-3 candidate alternatives, and a compact list of recent recognized glosses (with Clear) ready for Phase 5 token stream integration | ✓ |
| Single top gloss only | Minimal card showing only the latest predicted gloss and confidence without runner-ups or history | |
| Top gloss + recent gloss list without runner-ups | Skip top-3 alternatives and just show the latest gloss and recent sign history | |

**User's choice:** Top gloss + Top-3 runner-ups + recent gloss chips (Recommended)
**Notes:** Provides clear candidate visibility and sets up Phase 5's token stream.

---

## the agent's Discretion

- Exact `WlaslBiGRU` layer widths, dropout, label smoothing, and initial calibrated MSP/entropy thresholds.
- Exact Tailwind layout/styling and ARIA live-region details for `ModeSwitcher`, `PushToSignButton`, and `VocabularyCard`.

## Deferred Ideas

None — all discussion stayed within Phase 4 scope.
