# Phase 03: Stateful Fingerspelling Buffer & Dynamic Letter Recognition - Research

**Researched:** 2026-11-25
**Domain:** Temporal Trajectory Sequence Modeling (`J`/`Z`), Stateful Fingerspelling Sequence Decoding, Interactive Browser Text Buffer & Keyboard/Audio UX, React ErrorBoundary & UI Audit Remediation
**Confidence:** HIGH

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

#### Dynamic J & Z Recognition & Data Strategy (ALP-02)
- **D-01:** Acquire dynamic J and Z trajectory sequences via a **guided webcam landmark clip recorder paired with synthetic speed, scale, and mirror augmentation** (grounded finding: `dataset/ASL_Alphabet_Dataset/asl_alphabet_train/` contains only static J and Z images, with zero video or landmark trajectory clips). — **Reversibility:** `costly` — changing sequence acquisition format alters offline feature extraction, signer-independent split manifests, and temporal training pipelines.
- **D-02:** Ship the **guided webcam capture utility alongside a synthetic J/Z and static-negative trajectory bootstrap first** so end-to-end training, ONNX export, worker execution, and automated tests pass immediately offline, while supporting seamless fine-tuning on developer-recorded webcam clips at a human checkpoint.
- **D-03:** Arbitrate between static letters and dynamic gestures using a **parallel rolling-window temporal classifier** that outputs `J`, `Z`, or `Non-Dynamic` alongside the Phase 2 25-class static MLP (`alphabet_mlp.onnx`), overriding static predictions (such as `'I'` or `'D'`) whenever dynamic trajectory confidence clears its gate. — **Reversibility:** `costly` — defines dual static/dynamic inference orchestration inside `frontend/src/workers/inference.worker.ts` and `frontend/src/types/inference.ts`.
- **D-04:** **Register `J` or `Z` immediately** when the completed temporal stroke clears the classifier gate (without requiring an extra static endpoint hold), and briefly **suppress adjacent static `'I'` / `'D'` frames during refractory cooldown** so stroke entry/exit poses do not cause duplicate insertions.

#### Stateful Sequence Decoder & Candidate Preview (BUF-01, BUF-02)
- **D-05:** Use a **Balanced hold cadence (~350–400ms steady pose combined with rolling majority voting)** as the default letter commit timing, paired with an optional **speed preset selector** so users can tune responsiveness without sacrificing anti-flooding protection.
- **D-06:** Enforce strict **non-flooding consecutive repeat rules** for double letters (`"LL"`, `"OO"`): continuously holding a static sign never auto-repeats; emitting a consecutive identical letter requires either **briefly releasing through `IDLE` / `"nothing"` / transition OR performing a subtle lateral slide/bounce motion after the refractory cooldown**.
- **D-07:** Display real-time **candidate preview (`BUF-02`)** in two synchronized views: a **hold-progress indicator inside `LiveAlphabetCard`** tracking dwell progress toward locking, and a **muted ghost character preview at the active buffer cursor** immediately prior to commit.
- **D-08:** Confirm each committed character with a **brief visual highlight pulse** on commit; keep commit confirmation **silent by default with an optional subtle sound/click toggle**.

#### Phase 2 Carry-Forward Polish & Standby Behavior
- **D-09:** When toggling the camera **OFF**, **reset all live recognition state back to Standby** (`confidence`, `runnerUps`, `latencyMs`, active candidate dwell progress, and the rolling J/Z trajectory buffer) **while preserving the accumulated fingerspelled text buffer intact**.
- **D-10:** Bundle Phase 2 UI audit (`02-UI-REVIEW.md`) **priority functional, layout, and jargon-removal fixes** into Phase 3 frontend work:
  - Reset `useAlphabetClassifier` state cleanly when `enabled` becomes `false` and guard `LiveAlphabetCard` standby rendering from stale confidence/runner-up leaks.
  - Surface `useHandLandmarker().error` in `App.tsx` instead of remaining stuck on `"Loading Model..."`.
  - Wrap the application with a React `ErrorBoundary`.
  - Keep the confidence bar track mounted inside `LiveAlphabetCard` to eliminate the 22px layout shift on hand entry/exit.
  - Add responsive wrapping (`flex-wrap`) to headers and toolbars for mobile/tablet viewports, replace invalid `bg-slate-850/80` with a valid Tailwind slate class, and strip internal phase/requirement tags (`"Phase 02:"`, `"LND-02"`) from user-facing headers.

#### Fingerspelling Text Buffer Defaults (BUF-03 — Agent Discretion)
*(User opted to defer detailed UX choices on the optional Text Buffer layout/shortcuts area to planning/implementation defaults anchored to `BUF-03`.)*
- Place the editable fingerspelling buffer prominently in the right workspace column paired with `LiveAlphabetCard`.
- Expose explicit **SPACE, BACKSPACE, CLEAR, and PAUSE** UI controls plus matching physical keyboard shortcuts that stay inactive while a text input/textarea holds keyboard focus.
- **`PAUSE`** freezes appending newly decoded characters to the text buffer while keeping webcam preview, hand landmarks, and live candidate recognition visible.

### the agent's Discretion
- Temporal model architecture (`1D-CNN` vs compact `GRU`), rolling window length (`T`), derived temporal motion features (displacement deltas, fingertip velocities), and mirrored left/right trajectory augmentation details for `J` and `Z`, provided `ALP-02` isolation from static `I`/`D` holds and CPU WASM latency budget (`< 10ms`) are preserved.
- Exact visual placement/styling of the editable buffer, speed preset steps, optional audio cue synthesis (e.g., lightweight Web Audio click), keyboard shortcut keys (`Space`, `Backspace`, `Escape`/`Delete`, `P`), and lateral slide/bounce displacement threshold for double letters.
- Additional cosmetic cleanup from `02-UI-REVIEW.md` beyond `D-10` (such as strict 4-size typography normalization or slider active-track CSS) only where convenient while modifying touched components.

### Deferred Ideas (OUT OF SCOPE)
None — discussion remained strictly within Phase 3 scope (`ALP-02`, `BUF-01`, `BUF-02`, `BUF-03`, plus Phase 2 carry-forward polish). Isolated whole-word vocabulary (`WLASL100`), LLM gloss-to-English backend proxy + TTS, and academic metric evaluation remain scoped to Phases 4, 5, and 6 respectively.
</user_constraints>

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| **ALP-02** | System recognizes dynamic letters J and Z using a temporal trajectory sequence model over a rolling multi-frame window | Compact PyTorch `DynamicJZGRU` trained on `(T=24, F=140)` trajectory features (128-float locked frame + 12 palm-scaled wrist velocity & window-centered trajectory features), bootstrapped from real static `I`/`D`/negative handshapes + guided webcam landmark clip recorder (`scripts/record_dynamic_letters.py`), exported to ONNX Opset 17 (`dynamic_jz.onnx`, `~136 KB`, `0.172ms` WASM), evaluated in parallel inside `inference.worker.ts` with instant commit and `500ms` `'I'`/`'D'` suppression. |
| **BUF-01** | Stateful sequence decoder uses temporal majority voting (minimum consecutive stable frames) and refractory cooldown to emit exactly one character per deliberate pose | Pure TypeScript `SequenceDecoder` using wall-clock `performance.now()` dwell timing (`Fast 240ms`, `Balanced 375ms` default, `Deliberate 625ms`), rolling majority vote (`65%/70%/80%`) + minimum frame count guard, post-commit cooldown (`280/400/550ms`), strict zero auto-repeat on continuous hold, and release-gap or post-cooldown lateral bounce (`>= 0.35 * d_palm`) repeat unlock. |
| **BUF-02** | User can view a real-time candidate letter preview before the character is committed to the text buffer | Dual synchronized preview (`D-07`): permanently mounted `8px` (`h-2`) dwell progress bar inside `LiveAlphabetCard` charging `0% -> 100%` in `#4f46e5`, paired with a muted `slate-400` dashed-underline ghost glyph at the active insertion cursor in `FingerspellingBuffer`, cleared instantaneously on `IDLE`/Pause/Standby. |
| **BUF-03** | User can edit the accumulated fingerspelling buffer via interactive SPACE, BACKSPACE/DELETE, CLEAR, and PAUSE controls (both UI buttons and keyboard shortcuts) | `FingerspellingBuffer` + `DecoderControls` in right workspace column (`lg:col-span-5`) directly beneath `LiveAlphabetCard`: `Insert Space` (`Space`), `Backspace Character` (`Backspace`), inline-confirmed `Clear Buffer` (`Escape`), `Pause Capture`/`Resume Capture` (`P`), inline `<textarea>` edit mode, and global keydown listener guarded against `INPUT`/`TEXTAREA`/`SELECT`/`BUTTON`/`contenteditable` focus. |
</phase_requirements>

---

## Project Constraints (from GEMINI.md)

Actionable directives verified from `GEMINI.md`:
- [VERIFIED: GEMINI.md:13-17]
  > - **Platform**: Browser deployment with CPU inference (WASM) — Must run smoothly on standard laptops without dedicated GPUs.
  > - **Privacy**: Raw webcam frames remain local on-device — Never streamed to backend or third-party LLMs.
  > - **Security**: LLM API keys must stay server-side behind FastAPI — No frontend exposure.
  > - **Linguistic**: Must strictly respect ASL grammar and conventions — Not British/Indian sign language, and distinct from signed English.
  > - **Reproducibility**: Signer-independent data splits and versioned datasets — Prevent data leakage between train and test sets.
- [VERIFIED: GEMINI.md:117-124]
  > - `Legacy @mediapipe/hands and @mediapipe/camera_utils` -> `Use @mediapipe/tasks-vision using FilesetResolver.forVisionTasks and HandLandmarker.createFromOptions.`
  > - `Streaming Live Webcam Frames to External Cloud/LLM` -> `Local client-side perception: run MediaPipe and ONNX in the browser; only transmit finalized, structured recognition tokens (INT-01) to the backend.`
  > - `Python 3.14 for Machine Learning Development` -> `Use Python 3.11 (or verified 3.12) in dedicated virtual environments.`
  > - `Random Train/Test Splitting (train_test_split(shuffle=True)) on Video/Signer Data` -> `Use Signer-Independent (SI) splits partitioned strictly by Signer ID using GroupKFold or benchmark-defined split metadata (WLASL / ASL Citizen).`
  > - `Direct Frame-Level Character Emission (No Buffer/Debounce)` -> `Implement a Stateful Sequence Decoder with rolling window voting (>= 65--70%), stable hold duration thresholds (300--400ms), and refractory cooldown timers.`
- [VERIFIED: .gitignore:1-13]
  > `dataset/`
  > `data/`

---

## Summary

Phase 03 closes the gap between Phase 2's per-frame static handshape recognizer (`alphabet_mlp.onnx`, 25 classes: `A`–`I`, `K`–`Y`, `nothing`) and an interactive, complete A–Z fingerspelling experience. There are four tightly coupled engineering pillars:

1. **Dynamic J & Z Trajectory Pipeline (`ALP-02`, `D-01`–`D-04`):** Because `dataset/ASL_Alphabet_Dataset/asl_alphabet_train/` only contains static images (`7,503` J and `7,410` Z `.jpg`/`.jpeg` stills verified locally), and because Phase 1's `normalize_frame` centers each frame individually on the wrist $P_0(t) = (0,0,0)$ — erasing global hand translation needed to distinguish a spatial `'Z'` zigzag from a stationary `'D'` — the temporal classifier needs **both** the locked 128-float frame representation and **12 derived palm-scaled global wrist motion features** per timestep ($F = 140$, $T = 24$ frames). A compact PyTorch `DynamicJZGRU` (`Linear(140->64) + ReLU + GRU(64,64) + Linear(64->3)`) trained on a grounded synthetic bootstrap (built from real `data/features/alphabet_*.npz` static `'I'`/`'D'`/negative handshapes split *before* synthesis/mirroring) plus a guided MediaPipe landmark clip recorder (`scripts/record_dynamic_letters.py`, matching browser unflipped camera coordinates and storing landmarks only, never raw video) exports to ONNX Opset 17 (`~136 KB`) and executes in **`0.172 ms`** on `onnxruntime-web` WASM (`numThreads = 1`).
2. **Parallel Dual-Model Worker & Arbitration (`D-03`, `D-04`):** `frontend/src/workers/inference.worker.ts` runs both `alphabet_mlp.onnx` (`[1, 128]`) and `dynamic_jz.onnx` (`[1, 24, 140]`) inside the existing non-blocking drop-frame Web Worker (total latency `< 1.5 ms`), keeping `handAnchors?: Float32Array` optional on `CLASSIFY` and `dynamicModelUrl?: string` optional on `INIT` so every Phase 2 contract and test continues passing. When `dynamic_jz.onnx` clears its confidence gate for `'J'` or `'Z'`, it overrides the static prediction with `source: 'dynamic'`, flushes the worker's rolling ring buffer immediately so the completed stroke fires once, commits `'J'` or `'Z'` without a stationary end-hold, and suppresses adjacent `'I'`/`'D'` static poses for a `500ms` cooldown.
3. **Stateful Sequence Decoder & Fingerspelling Buffer (`BUF-01`–`BUF-03`, `D-05`–`D-08`):** A pure TypeScript `SequenceDecoder` decoupled from React DOM enforces wall-clock `performance.now()` dwell timing (`Fast: 240ms`, `Balanced: 375ms`, `Deliberate: 625ms`), rolling majority vote ratios (`65%/70%/80%`) with minimum stable frame counts, zero auto-repeat on continuous static holds, and double-letter unlock via either an `IDLE`/transition release gap or a post-cooldown lateral wrist slide/bounce (`>= 0.35 * d_palm`). `LiveAlphabetCard` and `FingerspellingBuffer` render synchronized pre-commit feedback (permanently mounted `8px` dwell track + muted ghost cursor glyph), `400ms` emerald commit pulse (with `prefers-reduced-motion` support and opt-in Web Audio API click), inline `<textarea>` editing, inline clear confirmation, Pause mode, and focus-guarded global keyboard shortcuts (`Space`, `Backspace`, `Escape`, `P`).
4. **Camera-Stop Standby Reset & Phase 2 UI Audit Fixes (`D-09`, `D-10`, `03-UI-SPEC.md`):** Turning the camera OFF resets `useAlphabetClassifier`, `SequenceDecoder`, and the worker trajectory buffer cleanly to Standby while preserving `bufferText`; `App.tsx` surfaces `useHandLandmarker().error` and wraps the root in a React `ErrorBoundary`; `LiveAlphabetCard` mounts both `8px` progress tracks permanently (`0px` height shift); headers/toolbars add `flex-wrap gap-2`; invalid `bg-slate-850/80` becomes `bg-slate-800/60`; and all internal tags (`"Phase 02:"`, `"LND-02"`) are stripped while reconciling UI copy, 4-size/2-weight typography, 4px spacing, and `#4f46e5` accent reservation per approved `03-UI-SPEC.md`.

**Primary recommendation:** Implement `DynamicJZGRU` (`(1, 24, 140)` $\to$ `["J", "Z", "Non-Dynamic"]`) paired with cross-language Python/TS trajectory feature parity (`< 1e-5`), decouple `SequenceDecoder`, buffer state, keyboard guard, and Web Audio cue into pure TypeScript modules tested under Vitest's Node environment, and integrate dual-model worker arbitration + `03-UI-SPEC.md` UI fixes cleanly across `inference.worker.ts`, `useAlphabetClassifier.ts`, `LiveAlphabetCard.tsx`, `FingerspellingBuffer.tsx`, and `App.tsx`.

---

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| **Dynamic Landmark Clip Recording & Bootstrap Synthesis** | Offline Python (`scripts/record_dynamic_letters.py`, `scripts/prepare_dynamic_data.py`) | — | Captures anonymized 21-landmark sequences (never raw video) from webcam using unflipped MediaPipe frames matching browser coordinates; synthesizes speed/scale/mirror-augmented clips from split-isolated real static handshapes. |
| **Temporal Feature Extraction & Parity Rig** | Shared (`src/asl/features/trajectory.py` & `frontend/src/features/trajectory.ts`) | — | Computes exact 140-float `[128 locked + 12 wrist velocity & window-centered trajectory]` frames over `T=24` rolling windows with cross-language `< 1e-5` parity fixtures. |
| **Temporal J/Z Model Training & ONNX Export** | Offline Python (`src/asl/models/dynamic_jz.py`, `scripts/train_dynamic.py`, `scripts/export_dynamic_onnx.py`) | — | Trains `DynamicJZGRU` on CUDA/CPU, asserts macro/per-class dynamic metrics, exports Opset 17 `dynamic_jz.onnx` with `< 1e-5` PyTorch/ORT parity. |
| **Dual Static + Dynamic ONNX Inference & Trajectory Ring Buffer** | Browser Client (Web Worker WASM — `inference.worker.ts`) | — | Runs `alphabet_mlp.onnx` + `dynamic_jz.onnx` off the UI thread (`< 1.5ms`), maintains `T=24` ring buffer, flushes on dynamic hit or zero-presence/reset, arbitrates dynamic override (`J`/`Z` vs `Non-Dynamic`). |
| **Stateful Sequence Decoding & Repeat Guard** | Browser Client (Main Thread Pure TS — `sequenceDecoder.ts`) | — | Converts frame stream predictions + `handAnchors` into debounced single character commits via wall-clock majority voting, cooldowns, `'I'`/`'D'` suppression, and release/lateral-bounce double-letter rules. |
| **Fingerspelling Buffer, Keyboard Shortcuts & Opt-in Audio Cue** | Browser Client (React UI + Pure Helpers — `FingerspellingBuffer.tsx`, `audioCue.ts`) | — | Manages editable text buffer, ghost preview, `400ms` commit pulse, `SPACE`/`BACKSPACE`/`CLEAR`/`PAUSE` controls, focus-guarded shortcuts, and Web Audio `AudioContext` click synthesis. |
| **Standby Reset, Error Boundary & Audit Fixes** | Browser Client (React Hooks & Components — `useAlphabetClassifier.ts`, `ErrorBoundary.tsx`, `App.tsx`) | — | Resets live classifier/decoder state on camera OFF while preserving `bufferText`; surfaces MediaPipe init errors; catches runtime crashes cleanly. |

---

## Standard Stack

### Core (Existing Pinned Workspace Dependencies — Zero New Installs Required)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| **Python** | `3.12.16` (`.venv`) | Offline dynamic clip recording, synthesis, GRU training, ONNX export | Verified installed in `.venv/bin/python` (`Python 3.12.16`); `pyproject.toml:10` `"requires-python = \">=3.11\""`, `.python-version:1` `"3.12"`. Note: system `/usr/bin/python3` is `3.14.10` — always invoke `.venv/bin/python`. [VERIFIED: `pyproject.toml:10`, `.python-version:1`] |
| **PyTorch** | `2.15.0+cu132` | `DynamicJZGRU` training on local RTX 3050 GPU & ONNX Opset 17 export | `"torch==2.15.0"` (`cuda: True`); exports `nn.GRU` + `nn.Linear` cleanly to Opset 17 with `max_diff <= 1.19e-7` verified locally. [VERIFIED: `pyproject.toml:13`, runtime probe] |
| **MediaPipe Tasks Vision (Python)** | `1.2.3` | Offline webcam landmark recording matching browser `hand_landmarker.task` | `"mediapipe==1.2.3"`; uses identical `frontend/public/models/hand_landmarker.task` bundle as browser client. [VERIFIED: `pyproject.toml:14`, runtime probe] |
| **OpenCV Python** | `5.1.0` | Webcam capture & flipped selfie UI preview during guided clip recording | `"opencv-python==5.1.0.95"`; mirrors `scripts/test_webcam.py` pattern cleanly. [VERIFIED: `pyproject.toml:15`, runtime probe] |
| **ONNX / ONNX Runtime (Python)** | `1.23.2` / `1.32.0` | Graph verification (`onnx.checker`) and CPU numerical parity assertion | `"onnx==1.23.2"`, `"onnxruntime==1.32.0"`; verified `max_diff <= 1.19e-7` against PyTorch GRU across batches `1, 8, 32`. [VERIFIED: `pyproject.toml:16-17`, runtime probe] |
| **scikit-learn** | `1.9.1` | Group-aware signer/take splits (`GroupShuffleSplit` / `StratifiedGroupKFold`) and F1 metrics | `"scikit-learn==1.9.1"`; enforces leak-free splits before trajectory augmentation. [VERIFIED: `pyproject.toml:18`, runtime probe] |
| **onnxruntime-web** | `1.31.1` | In-browser Web Worker CPU WASM SIMD inference (`alphabet_mlp.onnx` + `dynamic_jz.onnx`) | `"onnxruntime-web": "^1.31.1"`; verified `0.172ms` WASM inference for `DynamicJZGRU` in local Node runtime. [VERIFIED: `frontend/package.json:15`, runtime probe] |
| **React / React DOM** | `18.3.1` | Component UI (`ErrorBoundary`, `LiveAlphabetCard`, `FingerspellingBuffer`, `DecoderControls`) | `"react": "^18.3.1"`, `"react-dom": "^18.3.1"`. [VERIFIED: `frontend/package.json:16-17`] |
| **TypeScript** | `5.9.3` (spec `^5.7.2`) | Strict typed worker protocol, sequence decoder state machine, and UI props | `"typescript": "^5.7.2"` (resolved `5.9.3`). [VERIFIED: `frontend/package.json:24`, runtime probe] |
| **Lucide React** | `0.460.0` | Accessible iconography (`VolumeX`, `Volume2`, `Pause`, `Play`, `Delete`, `Trash2`, `Space`, etc.) | `"lucide-react": "^0.460.0"` (`"Icon library | lucide-react (0.460.0)"`). [VERIFIED: `frontend/package.json:14`, `03-UI-SPEC.md:24`] |
| **Vitest & Pytest** | `2.1.9` / `9.2.0` | Automated unit, integration, and cross-language parity tests | `"vitest": "^2.1.8"` (`"environment: 'node'"`), `"pytest==9.2.0"`. Currently 108 Vitest + 21 Pytest passing. [VERIFIED: `frontend/vite.config.ts:62-65`, `pyproject.toml:23`] |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| **Compact `GRU` (`DynamicJZGRU`)** | Pure strided `1D-CNN` (`TemporalCNN`) | Empirical check in local WASM (`numThreads=1`): `GRU` (`34.2K` params, `135.7 KB`) ran in **`0.172 ms`** (`max_diff 1.19e-7`) vs `TemporalCNN` (`43.5K` params, `171.6 KB`) at **`0.209 ms`** (`max_diff 1.86e-8`). While `TemporalCNN` has zero TorchScript RNN export warnings, `GRU` naturally handles variable stroke onset timing inside a rolling 24-frame window (reset gate ignores early static `'I'`/`'D'` hold frames and outputs completed stroke state at `t = T-1`), making it superior for streaming `J`/`Z` recognition (`project.md §4.3`, `STACK.md`). |
| **`GRU` with global wrist trajectory (`F=140`)** | `GRU` on locked 128-float `normalize_frame` only (`F=128`) | `normalize_frame` translates $P_0$ to `(0,0,0)` on every frame independently, which discards spatial translation when tracing `'Z'` with a steady `'D'` handshape. Appending 12 palm-scaled wrist velocity & window-centered trajectory floats preserves `'Z'` zigzag geometry cleanly while keeping the 128-float Phase 1 vector unaltered. |
| **Heuristic DTW / Rule-Based Stroke Matcher** | Trained `DynamicJZGRU` (`J`, `Z`, `Non-Dynamic`) | Hand-tuned DTW thresholds break across signing speeds, mirror orientations, and double-letter lateral bounces (`D-06`), whereas a trained 3-class sequence model learns joint handshape (`I` pinky vs `D` index) + motion trajectory discrimination (`D-03` locked). |
| **Pure TS Controller / State Machine + `renderToString` Tests** | Adding `jsdom` + `@testing-library/react` | Existing repo configures `environment: 'node'` (`frontend/vite.config.ts:64`) with zero DOM test packages installed. Keeping `SequenceDecoder`, `BufferController`, `handleBufferKeyDown`, and `CommitAudioCue` as pure TypeScript modules preserves sub-second zero-install Vitest execution without modifying test harness dependencies. |

**Installation:**
No new packages required — existing `.venv` and `frontend/node_modules/` satisfy all Phase 3 dependencies.

---

## Package Legitimacy Audit

Phase 3 introduces **zero new external npm or PyPI packages**. All dependencies are already pinned in the repository (`pyproject.toml`, `requirements-lock.txt` with SHA-256 hashes, `frontend/package.json`, `frontend/package-lock.json` with SHA-512 integrity).

| Package | Registry | Version (Verified Local) | Lockfile Integrity | Verdict | Disposition |
|---------|----------|--------------------------|--------------------|---------|-------------|
| `torch` | PyPI | `2.15.0+cu132` | `requirements-lock.txt` (SHA-256) | `[OK]` | Existing — approved |
| `onnx` / `onnxruntime` | PyPI | `1.23.2` / `1.32.0` | `requirements-lock.txt` (SHA-256) | `[OK]` | Existing — approved |
| `mediapipe` / `opencv-python` | PyPI | `1.2.3` / `5.1.0` | `requirements-lock.txt` (SHA-256) | `[OK]` | Existing — approved |
| `scikit-learn` / `numpy` | PyPI | `1.9.1` / `2.5.5` | `requirements-lock.txt` (SHA-256) | `[OK]` | Existing — approved |
| `onnxruntime-web` | npm | `1.31.1` | `frontend/package-lock.json` (SHA-512) | `[OK]` | Existing — approved |
| `@mediapipe/tasks-vision` | npm | `0.10.35` | `frontend/package-lock.json` (SHA-512) | `[OK]` | Existing — approved |
| `react` / `react-dom` | npm | `18.3.1` | `frontend/package-lock.json` (SHA-512) | `[OK]` | Existing — approved |
| `lucide-react` | npm | `0.460.0` | `frontend/package-lock.json` (SHA-512) | `[OK]` | Existing — approved |

**Packages removed due to `[SLOP]` verdict:** None.
**Packages flagged as suspicious `[SUS]`:** None for Phase 3 runtime. *(Note: running `gsd_run query package-legitimacy check --ecosystem npm tailwindcss` in this offline sandbox returned `exists: null` / `SUS` solely due to blocked outbound registry metadata lookup; see Open Question #1 regarding `frontend/index.html:8` Tailwind CDN.)*

---

## Architecture Patterns

### System Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                              OFFLINE DYNAMIC J/Z TRAINING PIPELINE                       │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│  ┌──────────────────────────┐     ┌──────────────────────────────┐                       │
│  │ Static Base Handshapes   │     │ Guided Webcam Clip Recorder  │ (Unflipped MP frames  │
│  │ data/features/alphabet_* │     │ scripts/record_dynamic_      │  matching browser;    │
│  │ (real I, D, A-Y, nothing)│     │ letters.py -> data/raw/      │  landmarks JSON/NPZ   │
│  └────────────┬─────────────┘     │ dynamic_letters/             │  only — zero video)   │
│               │                   └──────────────┬───────────────┘                       │
│               ▼                                  ▼                                       │
│  ┌───────────────────────────────────────────────────────────────┐                       │
│  │ Source-Level Split FIRST -> Speed/Scale/Mirror Augmentation   │ (Includes I/D linear  │
│  │ src/asl/features/trajectory.py -> T=24 x F=140 float32 clips  │  bounces & partial    │
│  └────────────────────────────┬──────────────────────────────────┘  strokes as negatives)│
│                               ▼                                                          │
│  ┌─────────────────────────────────────┐   ┌──────────────────────────────────────────┐  │
│  │ scripts/train_dynamic.py            │──▶│ scripts/export_dynamic_onnx.py           │  │
│  │ DynamicJZGRU (140 -> 64 -> 3)       │   │ Opset 17, ORT parity < 1e-5              │  │
│  │ Classes: ["J", "Z", "Non-Dynamic"]  │   │ -> frontend/public/models/dynamic_jz.onnx│  │
│  └─────────────────────────────────────┘   └──────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                                 BROWSER RUNTIME (ON-DEVICE CPU)                          │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│  Webcam (<video> unflipped to MP; CSS scaleX(-1) display)                                │
│    │                                                                                     │
│    ▼                                                                                     │
│  useHandLandmarker ──▶ error? ──▶ StatusAlerts ("Hand Tracker Offline") + Header Badge   │
│    │ HandDetection[]                                                                     │
│    ├───────────────────────────────┬───────────────────────────────┐                     │
│    ▼                               ▼                               ▼                     │
│  normalizeFrame() -> 128f    extractHandAnchors() -> 8f     SkeletonOverlay (<canvas>)   │
│    └───────────────┬───────────────┘                                                     │
│                    ▼  CLASSIFY { tensor: 128f, handAnchors?: 8f } (Drop-frame gated)     │
│  ┌────────────────────────────────────────────────────────────────────────────────────┐  │
│  │ Web Worker (inference.worker.ts — WASM SIMD, numThreads = 1)                       │  │
│  │                                                                                    │  │
│  │  Zero-Presence (63=0 & 127=0)? ──YES──▶ Reset Ring Buffer + Emit IDLE (0ms)        │  │
│  │       │ NO                                                                         │  │
│  │       ├──▶ alphabet_mlp.onnx [1, 128] ──▶ static top1, conf, runnerUps             │  │
│  │       └──▶ Ring Buffer (T=24, F=140) ──▶ dynamic_jz.onnx [1, 24, 140]              │  │
│  │                                               │                                    │  │
│  │            Arbitration: (dyn='J'|'Z' & conf >= gate)?                              │  │
│  │              ├── YES ──▶ Flush Ring Buffer; emit { label: J|Z, source: 'dynamic' } │  │
│  │              └── NO  ──▶ Emit static result { ..., source: 'static' }              │  │
│  └───────────────────────────────────────────────┬────────────────────────────────────┘  │
│                                                  ▼  RESULT                               │
│  ┌────────────────────────────────────────────────────────────────────────────────────┐  │
│  │ Main Thread Stateful SequenceDecoder (sequenceDecoder.ts)                          │  │
│  │                                                                                    │  │
│  │  cameraStatus !== 'active'? ──▶ Standby Reset (keep bufferText intact!)            │  │
│  │  isPaused?                  ──▶ Zero dwell/ghost, keep live card active            │  │
│  │  source === 'dynamic'?      ──▶ Commit J/Z immediately + 500ms suppress I/D        │  │
│  │  static label === lastCommitted & repeatLocked?                                    │  │
│  │     ├── Neither release gap nor bounce >= 0.35*d_palm ──▶ Repeat Guard (0% dwell)  │  │
│  │     └── Gap or lateral bounce after cooldown          ──▶ Unlock dwell charging    │  │
│  │  Majority vote >= preset ratio & elapsed >= dwellMs   ──▶ Commit + 400ms pulse/cue │  │
│  └───────────────┬───────────────────────────────┬────────────────────────────────────┘  │
│                  ▼                               ▼                                       │
│    LiveAlphabetCard (dwell bar + status)   FingerspellingBuffer (ghost + edit + keys)    │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

### Recommended Project Structure

```
src/asl/
├── features/
│   ├── normalization.py            # [EXISTING] Locked 128-float per-frame normalization
│   └── trajectory.py               # [NEW] 140-float temporal sequence feature builder + mirroring
├── models/
│   ├── alphabet_mlp.py             # [EXISTING] 25-class static MLP
│   └── dynamic_jz.py               # [NEW] Compact DynamicJZGRU (T=24, F=140 -> 3 classes)
scripts/
├── record_dynamic_letters.py       # [NEW] Guided webcam landmark clip recorder (landmarks only)
├── prepare_dynamic_data.py         # [NEW] Synthetic J/Z/negative bootstrap + split merger
├── train_dynamic.py                # [NEW] DynamicJZGRU trainer & evaluation report
└── export_dynamic_onnx.py          # [NEW] Opset 17 dynamic_jz.onnx export & parity check
tests/
├── fixtures/
│   └── trajectory_golden.json      # [NEW] Python-vs-TS parity test vectors for 24x140 sequences
├── test_dynamic_model.py           # [NEW] DynamicJZGRU shape, gradient, synthetic dataset tests
├── test_dynamic_onnx_export.py     # [NEW] ONNX structural check & <1e-5 parity verification
└── test_trajectory_parity.py       # [NEW] Pytest 140-float trajectory parity tests
frontend/
├── public/models/
│   ├── alphabet_classes.json       # [EXISTING] 25 static labels
│   ├── alphabet_mlp.onnx           # [EXISTING] 25-class static model
│   ├── dynamic_jz_classes.json     # [NEW] ["J", "Z", "Non-Dynamic"]
│   ├── dynamic_jz.onnx             # [NEW] ~136 KB temporal GRU model
│   └── hand_landmarker.task        # [EXISTING] MediaPipe 21-joint detector
└── src/
    ├── types/
    │   └── inference.ts            # [MODIFIED] PredictionSource, dynamic worker messages, decoder types
    ├── features/
    │   ├── normalization.ts        # [EXISTING] Locked 128-float math + add extractHandAnchors()
    │   ├── trajectory.ts           # [NEW] TS TrajectoryRingBuffer + 140-float builder matching Python
    │   ├── sequenceDecoder.ts      # [NEW] Pure TS majority voting, cooldown, bounce repeat guard
    │   ├── bufferControls.ts       # [NEW] Buffer editing actions & focus-guarded keyboard handler
    │   ├── audioCue.ts             # [NEW] Opt-in Web Audio API <40ms click synthesizer
    │   └── __tests__/
    │       ├── trajectory.test.ts          # [NEW] Cross-language parity (<1e-5) & ring buffer tests
    │       ├── sequenceDecoder.test.ts     # [NEW] Dwell presets, repeat guard, bounce, J/Z suppression
    │       └── bufferControls.test.ts      # [NEW] Space/Backspace/Clear/Pause + activeElement guard
    ├── workers/
    │   └── inference.worker.ts     # [MODIFIED] Dual static MLP + dynamic GRU arbitration
    ├── hooks/
    │   ├── useAlphabetClassifier.ts # [MODIFIED] Standby reset on !enabled, handAnchors forwarding
    │   └── useFingerspellingBuffer.ts # [NEW] React wrapper for decoder, buffer text, pulse & keys
    ├── components/
    │   ├── ErrorBoundary.tsx       # [NEW] React ErrorBoundary with Reload Application fallback
    │   ├── FingerspellingBuffer.tsx # [NEW] Editable buffer well, ghost preview, pulse, action bar
    │   ├── DecoderControls.tsx     # [NEW] Fast/Balanced/Deliberate presets + sound toggle
    │   ├── LiveAlphabetCard.tsx    # [MODIFIED] Dual 8px tracks (0px shift), dynamic J/Z badge, standby
    │   ├── CameraFeed.tsx          # [MODIFIED] Standby overlay + Start Camera Feed CTA
    │   ├── LatencyBadge.tsx        # [MODIFIED] "Inference: Xms • Y FPS • CPU WASM", tabular-nums
    │   ├── SensitivitySlider.tsx   # [MODIFIED] #4f46e5 filled active track + audit fixes
    │   ├── StatusAlerts.tsx        # [MODIFIED] MediaPipe error alert + copy alignment
    │   └── DeviceSelector.tsx      # [MODIFIED] Copy + spacing + focus ring alignment
    ├── App.tsx                     # [MODIFIED] Integrated buffer, Landmarker error, ErrorBoundary, layout polish
    └── main.tsx                    # [MODIFIED] Wrap <App /> with <ErrorBoundary>
```

---

### Pattern 1: Derived Temporal Feature Representation (`T=24`, `F=140`) & Coordinate Parity

**What:** Preserve the locked 128-float per-frame vector (`0..127`) intact while augmenting each timestep $t \in [0, 23]$ with 12 palm-scaled global wrist trajectory features (`128..139`) derived from `extractHandAnchors(hands)` (`8` floats: `[L_x0, L_y0, L_z0, L_dPalm, R_x0, R_y0, R_z0, R_dPalm]`).

**Why this exact layout matters (First Principles):**
- `normalizeFrame()` translates each frame's wrist $P_0(t)$ to `(0, 0, 0)`. While `'J'` exhibits wrist pronation/rotation visible inside `0..127`, `'Z'` is often signed by translating an extended-index `'D'` handshape in a 2D zigzag with minimal joint articulation. Without global wrist delta & window-centered trajectory features, `'Z'` collapses to stationary `'D'` frames.
- Subtracting the **window mean wrist coordinate** $\mu_{P_0}$ over active frames inside the 24-frame window and dividing by the **mean palm scale** $\bar{d}_{palm}$ makes trajectories invariant to both **where** the hand appears in the frame and **how far** the signer sits from the webcam.
- Per-slot layout for `handAnchors` (8 floats):
  - `0..3`: Left Hand `[x0, y0, z0, d_palm]` (`0.0` if absent)
  - `4..7`: Right Hand `[x0, y0, z0, d_palm]` (`0.0` if absent)
- Per-timestep appended motion vector (`12` floats at indices `128..139`):
  - `128..130`: Left wrist velocity `(x0[t] - x0[t-1]) / scale`, `(y0[t] - y0[t-1]) / scale`, `(z0[t] - z0[t-1]) / scale` (where `scale = max(d_palm[t], 1e-4)`, zero if Left absent at `t` or `t-1`)
  - `131..133`: Left window-centered position `(x0[t] - mean_x0) / mean_dPalm`, `(y0[t] - mean_y0) / mean_dPalm`, `(z0[t] - mean_z0) / mean_dPalm` (zero if Left absent at `t`)
  - `134..136`: Right wrist velocity (same formula for Slot 1)
  - `137..139`: Right window-centered position (same formula for Slot 1)

**Mirroring symmetry (`mirror_sequence`):**
- On `0..127`: apply exact Phase 2 `mirror_normalized_tensor` (`x -> -x`, swap Slot 0 `0..63` $\leftrightarrow$ Slot 1 `64..127`).
- On `128..139`: swap Left `[128..133]` $\leftrightarrow$ Right `[134..139]` and negate `x` velocity (`128, 134`) and `x` centered position (`131, 137`).
- **Critical insight on camera vs selfie mirroring:** In `CameraFeed.tsx` + `useHandLandmarker.ts`, MediaPipe evaluates **unflipped** raw `<video>` pixels while CSS `transform: scaleX(-1)` flips only the visual monitor. Some signers draw `'Z'`/`'J'` oriented for an observer facing them; others trace `'Z'`/`'J'` so it looks forward on their mirrored preview. Including **both** raw and horizontally flipped (`x -> -x` same-hand AND slot-swapped) variations in the training data ensures both signing habits work seamlessly! Meanwhile, `scripts/record_dynamic_letters.py` MUST feed **unflipped** frames to Python MediaPipe (flipping only the `cv2.imshow` display preview!) so recorded clips match browser MediaPipe geometry 1:1.

---

### Pattern 2: Compact `DynamicJZGRU` Architecture & Dual-Model Worker Arbitration (`D-03`, `D-04`)

**Model (`src/asl/models/dynamic_jz.py`):**
- Input shape: `(batch, 24, 140)` (`float32`)
- Architecture:
  - `Linear(140, 64)` + `ReLU` + `Dropout(0.2)`
  - `GRU(input_size=64, hidden_size=64, num_layers=1, batch_first=True)`
  - `Linear(64, 3)` $\to$ logits for `["J", "Z", "Non-Dynamic"]`
- Verified local metrics (benchmarked on workspace `torch==2.15.0`, `onnx==1.23.2`, `onnxruntime-web==1.31.1`):
  - Parameters: `34,179` (`135.7 KB` ONNX file)
  - PyTorch vs ONNX CPU `max_diff`: `2.24e-8` (batch 1), `4.47e-8` (batch 8), `1.19e-7` (batch 32)
  - Single-thread WASM latency (`numThreads = 1`): **`0.172 ms`**

**Worker Arbitration (`frontend/src/workers/inference.worker.ts`):**
- Keep `INIT` backward-compatible: `dynamicModelUrl?: string` and `dynamicClassesUrl?: string` are optional so Phase 2 worker tests omitting them pass without modification, while `useAlphabetClassifier` supplies `'/models/dynamic_jz.onnx'` and `'/models/dynamic_jz_classes.json'`.
- Add `{ type: 'RESET_TRAJECTORY' }` to `WorkerInMessage` so `useAlphabetClassifier` (on camera stop) can clear worker trajectory state.
- Maintain a `TrajectoryRingBuffer` (capacity `24`) inside the worker:
  - If `isZeroPresence(tensor)`: clear trajectory ring buffer and emit `INITIAL_IDLE_RESULT` (`source: 'static'`).
  - If elapsed time since last buffered frame `> 400ms`: clear stale ring buffer before pushing current frame so camera stutters never stitch two separate movements into a phantom gesture.
  - Run `alphabet_mlp.onnx` on `tensor` (`[1, 128]`).
  - Push `(tensor, handAnchors)` into `TrajectoryRingBuffer`. Only evaluate `dynamic_jz.onnx` once `ringBuffer.activeCount >= 10` (left-padding earlier slots up to `T = 24` with the earliest valid frame or zeros, matching Python training padding!).
  - **Dynamic gate & flush (`D-03`, `D-04`):**
    - Use `dynamicGate = Math.max(currentThreshold, 0.80)` (or calibrated `0.80` default so static `'I'`/`'D'` tremor never crosses into `'J'`/`'Z'`).
    - When `dynamicTop1` is `'J'` or `'Z'` AND `dynamicConf >= dynamicGate`:
      - **Flush `TrajectoryRingBuffer` immediately** so the exact same completed stroke cannot emit `'J'` or `'Z'` a second time on frame `t + 1`.
      - Emit `ClassificationResult` with `predictedLabel: dynamicTop1`, `confidence: dynamicConf`, `source: 'dynamic'`, `isIdle: false`, and combined/clamped `runnerUps`.

---

### Pattern 3: Stateful Sequence Decoder State Machine (`BUF-01`, `BUF-02`, `D-05`–`D-08`)

**Pure TypeScript State Machine (`frontend/src/features/sequenceDecoder.ts`):**

**Speed Preset Configuration (`03-UI-SPEC.md:189-192`):**

| Preset Key | Label | Dwell (`dwellMs`) | Majority Vote Ratio (`majorityRatio`) | Min Active Frames (`minFrames`) | Post-Commit Cooldown (`cooldownMs`) |
|------------|-------|-------------------|---------------------------------------|---------------------------------|-------------------------------------|
| `'fast'` | Fast | `240ms` | `0.65` (65%) | `4` | `280ms` |
| `'balanced'` (default) | Balanced | `375ms` | `0.70` (70%) | `5` | `400ms` |
| `'deliberate'` | Deliberate | `625ms` | `0.80` (80%) | `7` | `550ms` |

**Exact Transition Logic per Frame `(result: ClassificationResult, handAnchors?: Float32Array, nowMs: number)`:**

1. **Paused (`isPaused === true`) or Camera Standby:**
   - Clear `candidateLabel = null`, `dwellProgress = 0`, `ghostLabel = null`, clear rolling vote window. Never append to buffer.
2. **Dynamic Stroke Override (`result.source === 'dynamic'` and `(result.predictedLabel === 'J' || result.predictedLabel === 'Z')`):**
   - If `nowMs >= dynamicCooldownUntil`:
     - **Immediate commit** of `'J'` or `'Z'` (`committedChar = result.predictedLabel`).
     - Set `lastCommittedLabel = result.predictedLabel`, `repeatLocked = true`, `cooldownUntil = nowMs + preset.cooldownMs`, `dynamicCooldownUntil = nowMs + 500`.
     - Set `suppressedLabels` (`'J'` $\to$ `'I'`; `'Z'` $\to$ `'D'`) active until `dynamicCooldownUntil` (`500ms` per `03-UI-SPEC.md:185`).
     - Clear vote window and reset `dwellProgress = 1.0` for display pulse (`ghostLabel = null`).
3. **Adjacent Static Suppression (`D-04`):**
   - If `nowMs < dynamicCooldownUntil` and `result.predictedLabel` is in `suppressedLabels` (`'I'` after `'J'`, `'D'` after `'Z'`):
     - Treat frame as suppressed transition (do NOT charge dwell, do NOT display `'I'`/`'D'` ghost preview).
4. **Idle / `'nothing'` / Sub-Threshold (`result.isIdle || result.predictedLabel === null`):**
   - Push `{ label: null, timestampMs: nowMs }` into bounded vote window (`maxAgeMs = max(preset.dwellMs + 150, 500)`).
   - If consecutive idle duration `>= 120ms` (or `>= 3` consecutive idle frames), clear `repeatLocked = false` (Path A release gap for double letters `D-06`!), reset `candidateLabel = null`, `candidateStartMs = null`, `dwellProgress = 0`, `ghostLabel = null`.
5. **Active Static Prediction (`L = result.predictedLabel`):**
   - If `L !== lastCommittedLabel` after `nowMs >= cooldownUntil`: clear `repeatLocked = false` (or switching to a new letter `'A'` -> `'B'` clears repeat lock for `'A'` once `'B'` stabilizes or once cooldown expires). Wait: if `nowMs < cooldownUntil` (inside `400ms` post-commit refractory cooldown), hold `dwellProgress = 0` and `ghostLabel = null` so epenthesis immediately after commit doesn't start charging prematurely!
   - **Double-Letter Repeat Guard (`D-06`) when `L === lastCommittedLabel && repeatLocked`:**
     - Continuously holding `L` keeps `dwellProgress = 0`, `ghostLabel = null`, and sets status flag `isRepeatGuarded = true` (`"Repeat Guard: Release or slide slightly to repeat"`).
     - After `nowMs >= cooldownUntil`: inspect active wrist anchor `(wx, wy, dPalm)` vs `anchorAtCommit`.
     - Compute palm-normalized spatial displacement:
       $$d_{slide} = \frac{\sqrt{(w_x - w_{x,commit})^2 + (w_y - w_{y,commit})^2}}{\max(d_{palm}, 10^{-4})}$$
     - If `d_slide >= 0.35` (deliberate subtle lateral slide/bounce ~3–5 cm, well above `< 0.15` normal jitter):
       - Unlock `repeatLocked = false`, reset `candidateStartMs = nowMs`, clear old vote window, and allow dwell charging to start cleanly!
   - **Rolling Majority Vote & Dwell Charge:**
     - Push `{ label: L, timestampMs: nowMs }` to vote window, pruning frames older than `maxWindowAgeMs`.
     - Find modal label `M` in window; `ratio = count(M) / window.length`.
     - If `M !== null && ratio >= preset.majorityRatio && !repeatLocked && nowMs >= cooldownUntil`:
       - If `candidateLabel !== M`: set `candidateLabel = M`, `candidateStartMs = nowMs`.
       - `elapsed = nowMs - candidateStartMs`.
       - `dwellProgress = Math.min(1, elapsed / preset.dwellMs)`.
       - `ghostLabel = M` (shown muted at buffer cursor per `D-07`!).
       - If `elapsed >= preset.dwellMs && count(M) >= preset.minFrames`:
         - **Commit `M`!** Store `lastCommittedLabel = M`, `repeatLocked = true`, `cooldownUntil = nowMs + preset.cooldownMs`, `anchorAtCommit = currentAnchor`, reset `candidateLabel = null`, `dwellProgress = 0`, `ghostLabel = null`, clear vote window.
     - Else if `M !== candidateLabel`:
       - Reset `candidateLabel = null`, `candidateStartMs = null`, `dwellProgress = 0`, `ghostLabel = null`.

---

### Pattern 4: Focus-Guarded Keyboard Shortcuts & Opt-In Web Audio Cue (`BUF-03`, `D-08`)

**Keyboard Guard (`frontend/src/features/bufferControls.ts`):**
- Extract pure `resolveBufferShortcut(eventLike, context)` taking `{ key, code, ctrlKey, metaKey, altKey, activeTagName, isContentEditable, isEditingBuffer, isClearConfirmOpen, hasText }`:
  - If `isEditingBuffer`: ONLY `Escape` exits edit mode (`'EXIT_EDIT'`); all other keys pass through natively to `<textarea>`!
  - Else if `activeTagName` in `['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON']` or `isContentEditable`: return `null` (inactive while inputs/selects/buttons hold focus per `03-UI-SPEC.md:216`).
  - Else if `!ctrlKey && !metaKey && !altKey`:
    - `code === 'Space' || key === ' '` $\to$ `'INSERT_SPACE'` (caller invokes `e.preventDefault()`)
    - `key === 'Backspace'` $\to$ `'BACKSPACE'` (caller invokes `e.preventDefault()`)
    - `key === 'Escape'` $\to$ `isClearConfirmOpen ? 'CANCEL_CLEAR' : hasText ? 'REQUEST_CLEAR' : null`
    - `code === 'KeyP' || key.toLowerCase() === 'p'` $\to$ `'TOGGLE_PAUSE'`

**Web Audio Cue (`frontend/src/features/audioCue.ts`):**
- Lazy singleton `AudioContext` created/resumed **inside the user's click handler** when enabling `Enable Commit Sound` (satisfying MDN autoplay policy `[CITED: developer.mozilla.org]`).
- When playing commit cue (`soundEnabled === true`):
  - Wrap entirely in `try / catch` so Node Vitest / headless browsers / blocked audio policies never throw.
  - Use `OscillatorNode` (`type = 'triangle'`, `880 Hz` $\to$ `660 Hz` micro-click) + `GainNode` ramping `0.0001 -> 0.06` in `4ms` then exponentially down to `0.0001` at `35ms`, stopping at `40ms` (`< 40ms` contract in `03-UI-SPEC.md:202`) and disconnecting in `onended`.

---

### Anti-Patterns to Avoid

- **Training `DynamicJZGRU` on `normalize_frame` 128-floats alone:** Loses global wrist motion needed to distinguish `'Z'` trajectories from static `'D'` holds. Always include window-centered global trajectory + velocity (`128..139`).
- **Flipping Python OpenCV frames before MediaPipe during clip recording:** `frontend/src/hooks/useHandLandmarker.ts` runs MediaPipe on unflipped `<video>` pixels (`CameraFeed.tsx` flips visually via CSS only). Mirroring before MediaPipe in Python would invert `handedness` and `x`-direction relative to the browser. Flip ONLY the `cv2.imshow` preview copy in `record_dynamic_letters.py`.
- **Splitting augmented dynamic clips randomly across train/val/test:** Replicates Phase 2 Pitfall 1 (twin leakage). Partition unique source base clips / signer takes into train/val/test **before** applying speed scaling, temporal onset shifts, noise, or mirroring.
- **Forgetting to flush the worker trajectory ring buffer after `'J'`/`'Z'` commit:** Leaving the completed 24-frame stroke inside the ring buffer causes consecutive frames `t+1, t+2` to re-predict `'J'`/`'Z'` until the window slides past. Flush immediately on dynamic commit AND on `RESET_TRAJECTORY`/zero-presence.
- **Using `window.confirm()` for `Clear Buffer` or mutating state inside render:** `03-UI-SPEC.md:151` mandates inline non-blocking confirmation (`Confirm Clear` / `Keep Text`) inside `FingerspellingBuffer`.
- **Leaving stale Phase 2 UI assertions or fractional `.5` Tailwind classes in modified components:** Updating `LiveAlphabetCard`, `LatencyBadge`, `SensitivitySlider`, `StatusAlerts`, `DeviceSelector`, and `App.tsx` per `03-UI-SPEC.md` requires synchronized updates to `LiveAlphabetCard.test.tsx`, `SensitivityControls.test.tsx`, and `dashboardIntegration.test.tsx` where copy/classes intentionally changed.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| **Temporal sequence math in browser** | Custom JS matrix-multiply / GRU gate loops | `onnxruntime-web` WASM SIMD (`dynamic_jz.onnx`) | Hand-written JS recurrent loops suffer GC spikes and numerical drift; `onnxruntime-web` executes `DynamicJZGRU` in `0.172ms` with verified `< 1.2e-7` parity. |
| **Audio sample playback** | Bundling external `.mp3`/`.wav` assets or `<audio>` tags | Native Web Audio API (`AudioContext` + `OscillatorNode` + `GainNode`) | Zero extra network/asset fetches, instant `< 40ms` crisp click, works offline, and respects `DEP-03` minimal asset surface. |
| **Modal dialogs for Clear Buffer** | `window.confirm()` or third-party dialog libraries | Inline React confirmation banner (`Confirm Clear` / `Keep Text`) | Native `window.confirm` blocks browser event loops (stalling webcam/MediaPipe callbacks and breaking `detectForVideo` monotonic frame pacing). |
| **React DOM testing framework bloat** | Installing `jsdom` + `@testing-library/react` just for state machines | Pure TS state classes/functions (`SequenceDecoder`, `BufferController`, `TrajectoryRingBuffer`) + React `renderToString` | Matches existing Phase 1/2 Vitest `environment: 'node'` setup (`frontend/vite.config.ts:64`), executes in `< 1s` with zero new packages. |

**Key insight:** Separating pure state-machine logic (`sequenceDecoder.ts`, `trajectory.ts`, `bufferControls.ts`) from React UI shells lets Vitest verify every timing threshold, bounce edge case, cooldown suppression, and keyboard focus guard deterministically in `< 50ms` without brittle timer mocks or DOM harnesses.

---

## Common Pitfalls

### Pitfall 1: `'I'`/`'D'` Static Holds Triggering `'J'`/`'Z'`, or Double-Letter `'II'`/`'DD'` Bounces Misclassified as `'J'`/`'Z'`
**What goes wrong:** User holds `'I'` slightly unsteadily, or bounces `'D'` laterally to spell `"ADD"`, and the dynamic classifier emits `'J'` or `'Z'`.
**Why it happens:** If `Non-Dynamic` training samples only include completely frozen static frames, any slight motion triggers a dynamic class.
**How to avoid:**
1. Include **linear lateral slides and small double-letter bounces of `'I'` and `'D'`** + **partial/aborted `'J'`/`'Z'` prefixes** + **inter-letter transitions** explicitly as hard negatives in the `Non-Dynamic` training class.
2. Require minimum active frame count (`>= 10` frames) AND net spatial excursion before evaluating/gating dynamic predictions, with a strict dynamic gate (`>= 0.80`).
3. Verify zero false `'J'`/`'Z'` triggers on static `'I'`/`'D'` jitter and `'I'`/`'D'` lateral bounces in automated Pytest/Vitest evaluation tests!

### Pitfall 2: Post-Stroke `'JI'` / `'ZD'` Double Insertions
**What goes wrong:** Tracing `'J'` ends with the hand briefly holding the `'I'` handshape; tracing `'Z'` begins/ends in an index-pointed `'D'` shape, inserting `'JI'` or `'DZ'`.
**Why it happens:** Both static MLP and dynamic GRU run in parallel; right after the dynamic stroke completes, the static MLP classifies the resting pose as `'I'` or `'D'`.
**How to avoid:** Per `D-04` and `03-UI-SPEC.md:185`, flush the worker's rolling trajectory buffer immediately on `'J'`/`'Z'` commit AND suppress static `'I'` (after `'J'`) and `'D'` (after `'Z'`) inside `SequenceDecoder` for `500ms` (`dynamicCooldownUntil`), while hiding their ghost preview.

### Pitfall 3: Double-Letter Flooding vs Impossible Repeat (`"HELLO"`, `"LOOK"`)
**What goes wrong:** Either holding `'L'` emits `"LLLLL"` (flooding), or strict release lock makes `"LL"` awkward because the user has to drop their hand completely out of frame.
**Why it happens:** Timer-only cooldowns (`setTimeout` / `cooldownMs` alone) repeat every `cooldownMs` if you keep holding the pose! Conversely, requiring zero-presence forces lowering the hand entirely.
**How to avoid:** Maintain `repeatLocked = true` indefinitely while holding the same letter after commit. Unlock `repeatLocked` ONLY when either (a) `IDLE`/`'nothing'`/different stable label occurs for `>= 120ms`, OR (b) after `cooldownMs`, wrist anchor moves laterally/spatially by `>= 0.35 * d_palm` relative to `anchorAtCommit` (`D-06`).

### Pitfall 4: React Hook / Worker Backward Compatibility Breakage in Phase 2 Tests
**What goes wrong:** Modifying `INIT` or `CLASSIFY` signatures in `inference.worker.ts` breaks existing Phase 2 assertions in `frontend/src/workers/__tests__/inference.worker.test.ts` (`expect(mockCreateSession).toHaveBeenCalledWith('/models/alphabet_mlp.onnx', ...)`).
**Why it happens:** Phase 2 unit tests mock `fetch` and `ort.InferenceSession.create` once and call `INIT` without `dynamicModelUrl`.
**How to avoid:** Keep `dynamicModelUrl?: string` and `dynamicClassesUrl?: string` optional on `INIT`, and `handAnchors?: Float32Array` optional on `CLASSIFY`. Only initialize `dynamicSession` inside `handleWorkerMessage` when `data.dynamicModelUrl` is passed!

### Pitfall 5: Stale State & Layout Shift Bugs from Phase 2 (`02-UI-REVIEW.md`)
**What goes wrong:** Turning camera OFF leaves stale `confidence`, `runnerUps`, `latencyMs`, or an old `error` visible in `LiveAlphabetCard`; MediaPipe load failure leaves navbar stuck on `"Loading Model..."`; conditional confidence bar jumps card height by `22px`; `bg-slate-850/80` fails silently; `<header>` overflows at `375px`/`768px`.
**How to avoid:** Apply every item in `D-09` and `D-10`:
- Reset `useAlphabetClassifier` state `{ isReady: false, error: null, result: INITIAL_IDLE_RESULT }` when `enabled` becomes `false` and in cleanup.
- Check `isCameraActive === false` **first** in `LiveAlphabetCard` before `error`, keep both `8px` (`h-2`) progress tracks permanently mounted (`w-0 opacity-0` when inactive), and zero `LatencyBadge` when `isCameraActive === false`.
- Destructure `error: landmarkerError` from `useHandLandmarker` in `App.tsx` and wire to header pill (`"Hand Tracker Offline"`) and `StatusAlerts`.
- Wrap `<App />` in `ErrorBoundary` (`main.tsx`).
- Replace `bg-slate-850/80` (`App.tsx:290`) with `bg-slate-800/60`, add `flex-wrap gap-2` to headers/toolbars, strip `"Phase 02:"` and `"LND-02"`, and enforce `03-UI-SPEC.md` 4-size/2-weight typography + 4px spacing scale across all touched files.

### Pitfall 6: `privacy.test.ts` Failing on New Files or `fetch` Usage
**What goes wrong:** Adding `fetch` outside `inference.worker.ts` or leaving `frontend/src/App.tsx` with disallowed patterns triggers `privacy.test.ts`.
**Why it happens:** `frontend/src/__tests__/privacy.test.ts:54-73` scans `App.tsx`, `normalization.ts`, etc. via regex for `fetch(`, `WebSocket`, `toDataURL`, `toBlob`, `POST`/`PUT`.
**How to avoid:** Keep ALL local model loading (`fetch('/models/...')`) strictly inside `inference.worker.ts`. Ensure `App.tsx`, `FingerspellingBuffer.tsx`, `trajectory.ts`, `sequenceDecoder.ts`, `bufferControls.ts`, and `audioCue.ts` make ZERO network or image-serialization calls.

---

## Code Examples

### 1. Dynamic Feature Extraction (`src/asl/features/trajectory.py` & `frontend/src/features/trajectory.ts`)
```python
# src/asl/features/trajectory.py (conceptual blueprint matching 128-float normalization.py)
import numpy as np
from asl.features.normalization import FEATURE_VECTOR_SIZE

TRAJECTORY_WINDOW_SIZE: int = 24
MOTION_FEATURES_PER_FRAME: int = 12  # [L_vx, L_vy, L_vz, L_cx, L_cy, L_cz, R_vx, R_vy, R_vz, R_cx, R_cy, R_cz]
TRAJECTORY_FEATURE_DIM: int = FEATURE_VECTOR_SIZE + MOTION_FEATURES_PER_FRAME  # 140
ANCHORS_DIM: int = 8  # [L_x0, L_y0, L_z0, L_dPalm, R_x0, R_y0, R_z0, R_dPalm]

def build_trajectory_tensor(frames_128: np.ndarray, anchors_8: np.ndarray) -> np.ndarray:
    """
    frames_128: shape (T, 128) float32
    anchors_8:  shape (T, 8) float32
    returns:    shape (T, 140) float32
    """
    T = frames_128.shape[0]
    out = np.zeros((T, TRAJECTORY_FEATURE_DIM), dtype=np.float32)
    out[:, :FEATURE_VECTOR_SIZE] = frames_128

    for slot_idx, (flag_idx, anchor_off, out_off) in enumerate([(63, 0, 128), (127, 4, 134)]):
        present = frames_128[:, flag_idx] == 1.0
        if not np.any(present):
            continue
        mean_pos = np.mean(anchors_8[present, anchor_off : anchor_off + 3], axis=0)
        mean_palm = max(float(np.mean(anchors_8[present, anchor_off + 3])), 1e-4)
        for t in range(T):
            if not present[t]:
                continue
            pos_t = anchors_8[t, anchor_off : anchor_off + 3]
            scale_t = max(float(anchors_8[t, anchor_off + 3]), 1e-4)
            # Centered spatial trajectory relative to window mean
            out[t, out_off + 3 : out_off + 6] = (pos_t - mean_pos) / mean_palm
            # Frame-to-frame velocity
            if t > 0 and present[t - 1]:
                pos_prev = anchors_8[t - 1, anchor_off : anchor_off + 3]
                out[t, out_off : out_off + 3] = (pos_t - pos_prev) / scale_t

    return out
```

### 2. PyTorch `DynamicJZGRU` & ONNX Opset 17 Export (`src/asl/models/dynamic_jz.py`)
```python
import torch
import torch.nn as nn

DYNAMIC_CLASSES = ["J", "Z", "Non-Dynamic"]

class DynamicJZGRU(nn.Module):
    def __init__(self, input_dim: int = 140, hidden_dim: int = 64, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, T=24, F=140)
        z = self.proj(x)
        out, _ = self.gru(z)
        return self.head(out[:, -1, :])

# Verified export parameters (torch==2.15.0, max_diff <= 1.19e-7, WASM 0.172ms):
# dummy_input = torch.randn(1, 24, 140, dtype=torch.float32)
# torch.onnx.export(model, dummy_input, path, export_params=True, opset_version=17,
#                   do_constant_folding=True, input_names=["input"], output_names=["output"],
#                   dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}, dynamo=False)
```

### 3. Opt-in Web Audio Click Synthesizer (`frontend/src/features/audioCue.ts`)
```typescript
// Source: MDN Web Audio API AudioContext / GainNode ramp specification [CITED: developer.mozilla.org]
export class CommitAudioCue {
  private ctx: AudioContext | null = null;

  public unlock(): void {
    try {
      const AudioCtx =
        typeof window !== 'undefined'
          ? window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
          : undefined;
      if (!AudioCtx) return;
      if (!this.ctx) {
        this.ctx = new AudioCtx();
      }
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
    } catch {
      // Silent fallback if audio blocked or unsupported
    }
  }

  public playCommitClick(): void {
    try {
      if (!this.ctx || this.ctx.state !== 'running') return;
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(880, now);
      osc.frequency.exponentialRampToValueAtTime(660, now + 0.032);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.06, now + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.036);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.onended = () => {
        osc.disconnect();
        gain.disconnect();
      };
      osc.start(now);
      osc.stop(now + 0.038);
    } catch {
      // Never break buffer operations if audio synthesis throws
    }
  }
}
```

---

## State of the Art

| Old Approach | Current Approach | Impact |
|--------------|------------------|--------|
| Treating J and Z as static single-frame snapshots (`26`-class static MLP) | Dual parallel inference: 25-class static MLP + rolling 24-frame `GRU` (`J`, `Z`, `Non-Dynamic`) with instant stroke commit and `500ms` `'I'`/`'D'` cooldown suppression | Eliminates `'I'`/`'J'` and `'D'`/`'Z'` static confusion while delivering natural stroke rhythm (`D-03`, `D-04`). |
| Naive frame-by-frame character emission or fixed `setTimeout` polling | Wall-clock (`performance.now()`) majority-vote dwell (`Fast`/`Balanced`/`Deliberate`), refractory cooldown, and release/lateral-bounce double-letter gate | Eliminates `30 char/s` flooding while keeping double letters (`"HELLO"`, `"LOOK"`) fast and ergonomic (`D-05`, `D-06`). |
| Conditional DOM progress bars & unguarded worker cleanup | Permanently mounted `8px` (`h-2`) dual progress bars (`0px` layout shift), explicit camera-stop Standby reset preserving text buffer, and React `ErrorBoundary` + MediaPipe error surfacing | Resolves all Phase 2 UI audit (`02-UI-REVIEW.md`) Pillar 2 & Pillar 6 reliability blockers (`D-09`, `D-10`). |

**Deprecated/outdated:**
- Legacy `@mediapipe/hands` and `@mediapipe/camera_utils` — replaced by `@mediapipe/tasks-vision` (`0.10.35`).
- `bg-slate-850/80` (`frontend/src/App.tsx:290`) — invalid Tailwind v3 utility; replaced with `bg-slate-800/60`.

---

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | `0.35 * d_palm` spatial excursion after cooldown cleanly separates deliberate double-letter lateral slides/bounces from involuntary hand tremor (`< 0.15 * d_palm`) across typical webcams. | Architecture Patterns (§3), Pitfall 3 | If too high, users must exaggerate bounce; if too low, hand jitter may unlock repeat. Configurable constant (`LATERAL_BOUNCE_THRESHOLD = 0.35`) easy to tune at human checkpoint. |
| A2 | `dynamicGate = max(currentThreshold, 0.80)` prevents static `'I'`/`'D'` tremor or double-letter bounces from triggering `'J'`/`'Z'` while catching live webcam strokes. | Architecture Patterns (§2) | Needs validation on real developer-recorded webcam clips during the Phase 3 human checkpoint (`D-02`). |
| A3 | Keeping `frontend/index.html:8`'s `<script src="https://cdn.tailwindcss.com"></script>` until Phase 6 packaging (vs installing `tailwindcss` locally now) aligns with `03-UI-SPEC.md` (`Tool: none`) and `03-CONTEXT.md` (`D-10`). | Open Questions (#1) | Production `vite build` output (`dist/`) relies on online Tailwind CDN unless bundled via local `tailwindcss` + PostCSS. |

---

## Open Questions (RESOLVED)

1. **Offline Tailwind CSS Compilation (`02-UI-REVIEW.md:134` vs `03-UI-SPEC.md:21`): (RESOLVED)**
   - *Resolution:* Per `03-CONTEXT.md` `D-10`, `03-UI-SPEC.md` (`Tool: none`), and offline sandbox constraints, `frontend/index.html` keeps the existing Tailwind setup during Phase 3 while Plans `03-04` and `03-06` resolve all utility, spacing (`4px`), typography (`4` sizes / `2` weights), and `bg-slate-800/60` issues; local `tailwindcss` + PostCSS bundling is scheduled for Phase 6 deployment packaging.

2. **Phase 2 UI Test Assertions Requiring Synchronized Updates (`D-10` & `03-UI-SPEC.md`): (RESOLVED)**
   - *Resolution:* Per Plans `03-04` (Tasks 2–3) and `03-06` (Tasks 1–2), synchronized updates to `LiveAlphabetCard.test.tsx`, `SensitivityControls.test.tsx`, `camera.test.tsx`, and `dashboardIntegration.test.tsx` are scheduled directly inside the exact same tasks that migrate each component to `03-UI-SPEC.md` copy and design tokens.

---

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| **Python `.venv`** | Training, recording, ONNX export | ✓ | `3.12.16` (`.venv/bin/python`) | — *(system `python3` is `3.14.10`; always use `.venv/bin/python`)* |
| **PyTorch + CUDA** | `DynamicJZGRU` training & ONNX export | ✓ | `2.15.0+cu132` (`cuda: True`, RTX 3050) | CPU fallback supported |
| **ONNX / ORT (Python)** | `dynamic_jz.onnx` check & parity | ✓ | `1.23.2` / `1.32.0` | — |
| **MediaPipe + OpenCV** | Guided webcam clip recorder | ✓ | `1.2.3` / `5.1.0` | — |
| **Node.js & npm** | Frontend build & Vitest | ✓ | `v26.13.1` / `12.2.3` | — |
| **ONNX Runtime Web** | Browser WASM inference (`numThreads=1`) | ✓ | `1.31.1` (`public/wasm/` present) | — |
| **Vitest & Pytest** | Automated verification suites | ✓ | `2.1.9` / `9.2.0` | — |
| **Webcam Hardware (`/dev/video0`)** | Guided live J/Z clip recording (`D-02` human checkpoint) | ⚠ Sandboxed | `/dev/video0`, `/dev/video1` (`crw-rw----+ nobody`) | Synthetic bootstrap (`D-02`) runs fully offline; user records real clips on host during human checkpoint |

---

## Validation Architecture

`"nyquist_validation": true` is enabled in `.planning/config.json:26` [VERIFIED: `.planning/config.json:26`].

### Test Framework
| Property | Value |
|----------|-------|
| Python Framework | `pytest` 9.2.0 (`pyproject.toml:23, 26-28`) |
| Python Quick run command | `.venv/bin/pytest tests/test_trajectory_parity.py tests/test_dynamic_model.py tests/test_dynamic_onnx_export.py -v` |
| Python Full suite command | `.venv/bin/pytest` |
| Frontend Framework | `vitest` 2.1.9 (`frontend/vite.config.ts:62-65`, `environment: 'node'`) |
| Frontend Quick run command | `npm --prefix frontend test -- -t "sequenceDecoder\|trajectory\|bufferControls" --run` |
| Frontend Full suite command | `npm test` (plus `npm --prefix frontend run build`) |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| **ALP-02** | `trajectory.py` vs `trajectory.ts` produce `< 1e-5` parity on 140-float `(24, 140)` sequences | Parity | `.venv/bin/pytest tests/test_trajectory_parity.py -v && npm --prefix frontend test -- -t "trajectory" --run` | ❌ Wave 0 |
| **ALP-02** | `DynamicJZGRU` trains on synthetic+webcam splits (leak-free), distinguishes `J`/`Z` from `Non-Dynamic` (`I`/`D` holds & bounces) | Unit / Integration | `.venv/bin/pytest tests/test_dynamic_model.py -v` | ❌ Wave 0 |
| **ALP-02** | `dynamic_jz.onnx` Opset 17 passes `onnx.checker` and `< 1e-5` ORT parity across batch sizes | Parity | `.venv/bin/pytest tests/test_dynamic_onnx_export.py -v` | ❌ Wave 0 |
| **ALP-02** | Dual worker arbitrates `J`/`Z` over static predictions and flushes rolling buffer | Unit | `npm --prefix frontend test -- -t "inference.worker" --run` | ✅ Extend existing |
| **BUF-01** | `SequenceDecoder` enforces Fast/Balanced/Deliberate dwell, majority voting, `500ms` `'I'`/`'D'` suppression, and zero auto-repeat + release/lateral-bounce unlock | Unit | `npm --prefix frontend test -- -t "sequenceDecoder" --run` | ❌ Wave 0 |
| **BUF-02** | `LiveAlphabetCard` renders permanently mounted `8px` confidence & dwell progress tracks (`0px` shift), dynamic `J`/`Z` badge, standby guard; `FingerspellingBuffer` renders ghost char & commit pulse | Component (`renderToString`) | `npm --prefix frontend test -- -t "LiveAlphabetCard\|FingerspellingBuffer" --run` | ✅ Extend / ❌ Wave 0 |
| **BUF-03** | `SPACE`, `BACKSPACE`, `CLEAR` (inline confirm), `PAUSE`/`RESUME` buttons + keyboard shortcuts with strict input/button focus guard; `ErrorBoundary` & MediaPipe error rendering | Unit / Integration | `npm --prefix frontend test -- -t "bufferControls\|FingerspellingBuffer\|dashboardIntegration" --run` | ❌ Wave 0 / ✅ Extend |
| **D-09 / DEP-03** | Camera stop resets classifier/decoder to Standby while preserving `bufferText`; zero video/network streaming enforced | Unit | `npm --prefix frontend test -- -t "useAlphabetClassifier\|privacy" --run` | ✅ Extend existing |

### Sampling Rate
- **Per task commit:** Quick run command for modified Python or TypeScript domain (`< 5s`)
- **Per wave merge:** `.venv/bin/pytest && npm test && npm --prefix frontend run build`
- **Phase gate:** Full automated suite green + human checkpoint verification of live guided J/Z recording, real-time word spelling (`"HELLO"`, `"JAZZ"`, `"ZOO"`), double-letter bounce, Pause/Edit/Shortcuts, and camera-stop Standby reset.

### Wave 0 Gaps
- [ ] `tests/fixtures/trajectory_golden.json` — golden 140-float `(24, 140)` sequence parity test vectors
- [ ] `tests/test_trajectory_parity.py` — Pytest 140-float trajectory math + mirroring invariance tests
- [ ] `tests/test_dynamic_model.py` — `DynamicJZGRU` tensor shape, gradient, and synthetic bootstrap evaluation tests
- [ ] `tests/test_dynamic_onnx_export.py` — `dynamic_jz.onnx` Opset 17 check & `< 1e-5` ORT parity tests
- [ ] `frontend/src/features/__tests__/trajectory.test.ts` — TS `TrajectoryRingBuffer` & golden vector parity tests
- [ ] `frontend/src/features/__tests__/sequenceDecoder.test.ts` — Speed presets, majority voting, repeat lock, lateral bounce, J/Z instant commit & `'I'`/`'D'` suppression tests
- [ ] `frontend/src/features/__tests__/bufferControls.test.ts` — Buffer actions, inline clear confirmation state, and `activeElement` keyboard focus guard tests
- [ ] `frontend/src/__tests__/FingerspellingBuffer.test.tsx` — Buffer rendering, ghost preview, commit pulse, pause badge, edit `<textarea>`, and `ErrorBoundary` fallback tests

---

## Security Domain

`"security_enforcement": true` and `"security_asvs_level": 1` are configured in `.planning/config.json:51-52` [VERIFIED: `.planning/config.json:51-52`].

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|------------------|
| **V2 Authentication** | No | Client-side local inference only (no user accounts or external auth in Phase 3). |
| **V3 Session Management** | No | No HTTP sessions; camera/buffer state lives strictly in browser component RAM. |
| **V4 Access Control** | No | Local single-user webcam interface; camera permission managed by browser `MediaDevices` API. |
| **V5 Input Validation** | **Yes** | Validate `CLASSIFY` `tensor` (`Float32Array(128)`) and optional `handAnchors` (`Float32Array(8)`, finite floats) in `inference.worker.ts`; validate recorded clip schemas in Python (`NaN`/`Inf` rejection, label allowlist `["J", "Z", "Non-Dynamic"]`); guard global keyboard handler against `INPUT`/`TEXTAREA`/`SELECT`/`BUTTON`/`contenteditable`. |
| **V6 Cryptography** | No | No cryptographic primitives implemented or required. |
| **V8 Data Protection / Privacy (`DEP-03`)** | **Yes** | Guided webcam recorder (`scripts/record_dynamic_letters.py`) extracts and saves **only anonymized landmark arrays** to gitignored `data/raw/dynamic_letters/` — zero `.mp4`/`.jpg` video capture; browser maintains zero video egress (`privacy.test.ts`). |
| **V14 Build & Integrity** | **Yes** | `torch.load(..., weights_only=True)` in `export_dynamic_onnx.py`; `onnx.checker.check_model` + `< 1e-5` parity check; XSS prevention in `FingerspellingBuffer` & `LiveAlphabetCard` via pure JSX text node binding (never `dangerouslySetInnerHTML`); React `ErrorBoundary` hides raw stack traces from unauthenticated users (`Copywriting Contract`). |

### Known Threat Patterns for Stack

| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| **DOM XSS via Editable Buffer / Model Labels** | Tampering | Render `bufferText`, `ghostChar`, and predicted labels strictly as JSX text nodes (`{char}`); sanitize nothing via `innerHTML` or `dangerouslySetInnerHTML`. |
| **Malformed `handAnchors` / `tensor` Crashing WASM Worker** | Denial of Service / Tampering | Check `handAnchors instanceof Float32Array && handAnchors.length === 8` and reject non-finite values (`Number.isFinite`) before pushing into `TrajectoryRingBuffer`. |
| **Arbitrary Pickle Execution on Checkpoint Load** | Tampering | Always load `data/models/dynamic_jz.pth` using `torch.load(..., weights_only=True)` and `.npz` archives with `allow_pickle=False`. |
| **Raw Participant Video Persisted to Repo** | Information Disclosure | `record_dynamic_letters.py` writes landmark coordinates only inside `data/raw/dynamic_letters/` (covered by `.gitignore` `data/`). |
| **Error Stack Leakage / Unhandled Render Crash** | Information Disclosure / DoS | `ErrorBoundary` displays sanitized `03-UI-SPEC.md` recovery message (`"Workspace Error Encountered..."`) rather than dumping raw stack traces into DOM. |

---

## Sources

### Primary (HIGH confidence — directly verified in codebase & local tools)
- `.planning/phases/03-stateful-fingerspelling-buffer-dynamic-letter-recognition/03-CONTEXT.md` — Locked decisions `D-01` through `D-10` [VERIFIED: read lines 1-123]
- `.planning/phases/03-stateful-fingerspelling-buffer-dynamic-letter-recognition/03-UI-SPEC.md` — Approved visual, typography, spacing, color, copywriting, and interaction contract [VERIFIED: read lines 1-268]
- `.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UI-REVIEW.md` — Carry-forward UI audit findings [VERIFIED: read lines 1-160]
- `frontend/src/types/inference.ts`, `frontend/src/workers/inference.worker.ts`, `frontend/src/hooks/useAlphabetClassifier.ts`, `frontend/src/hooks/useHandLandmarker.ts`, `frontend/src/components/LiveAlphabetCard.tsx`, `frontend/src/App.tsx` — Verified exact Phase 2 symbols, types, and bugs [VERIFIED: read all files]
- `src/asl/features/normalization.py`, `src/asl/models/alphabet_mlp.py`, `scripts/extract_landmarks.py`, `scripts/train_alphabet.py`, `scripts/export_onnx.py` — Verified Python ML/ONNX patterns and 25-class model metrics (`96.52%` Macro-F1) [VERIFIED: read all files]
- Local PyTorch `2.15.0` + ONNX `1.23.2` + `onnxruntime-web 1.31.1` empirical benchmark — Verified `DynamicJZGRU` (`34,179` params, `135.7 KB`, `max_diff <= 1.19e-7`, `0.172ms` WASM) vs `TemporalCNN` (`43,523` params, `171.6 KB`, `max_diff <= 1.86e-8`, `0.209ms` WASM) [VERIFIED: executed in workspace]

### Secondary (MEDIUM confidence — official docs via web search)
- PyTorch ONNX Export Documentation — `torch.onnx.export` Opset 17 `GRU` and `Conv1d` dynamic axes behavior (`dynamo=False` vs `torch.export`) [CITED: pytorch.org]
- Microsoft ONNX Runtime Web Documentation — WASM operator coverage for `GRU` & `Conv1d` and `graphOptimizationLevel: 'all'` [CITED: onnxruntime.ai]
- MDN Web Audio API Documentation — User-gesture `AudioContext.resume()` autoplay rules and `GainNode` ramping to prevent click/pop artifacts [CITED: developer.mozilla.org]

### Tertiary (LOW confidence — literature context)
- ASL dynamic letter trajectory modeling (`1D-CNN`/`GRU` over MediaPipe hand landmarks) and temporal windowing literature [CITED: mdpi.com, `.planning/research/FEATURES.md`, `.planning/research/PITFALLS.md`]

---

## Metadata

**Confidence breakdown:**
- Standard Stack: HIGH — All packages already installed and verified locally (`torch 2.15.0`, `onnxruntime-web 1.31.1`, `react 18.3.1`, `vitest 2.1.9`, `pytest 9.2.0`), with empirical ONNX/WASM benchmarks executed on target runtimes.
- Architecture: HIGH — Pure TS state machines, 140-float trajectory parity contract, dual-model Web Worker arbitration, and `03-UI-SPEC.md` UI contracts align seamlessly with existing Phase 1/2 code.
- Pitfalls: HIGH — Mirroring alignment, `'I'`/`'D'` cooldown suppression, double-letter lateral bounce calibration, Phase 2 test assertion deltas, and UI audit edge cases are explicitly accounted for.

**Research date:** 2026-11-25
**Valid until:** 2026-12-25 (stable ML/WASM/React stack)
