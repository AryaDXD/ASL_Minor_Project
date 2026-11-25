# Phase 2 — UI Review

**Audited:** 2026-11-25
**Baseline:** `.planning/phases/02-static-alphabet-modeling-cpu-browser-inference/02-UI-SPEC.md` (approved)
**Screenshots:** not captured (no dev server on localhost:3000, 5173 or 8080 — code-only audit)
**Interaction captures:** off

---

## Pillar Scores

| Pillar | Score | Key Finding |
|--------|-------|-------------|
| 1. Copywriting | 2/4 | WARNING: Nearly all UI-SPEC Copywriting Contract strings diverge (`Start Feed`, `IDLE`, `UNCERTAIN`, raw `Inference Error`) and internal codes (`LND-02`, `Phase 02:`) leak into headers. |
| 2. Visuals | 2/4 | WARNING: Good desktop focal-point placement, but non-wrapping header/toolbars overflow on mobile/tablet, `CameraFeed` lacks standby CTA overlay, conditional progress bar causes 22px layout shift, and `bg-slate-850/80` is invalid. |
| 3. Color | 2/4 | WARNING: Solid 60/30 dark slate surface hierarchy and confidence themes, but `indigo` accent leaks onto 8+ unreserved elements, slider lacks filled `#4f46e5` track, and `Stop Feed` uses `rose-900/60` instead of `#e11d48` (`rose-600`). |
| 4. Typography | 1/4 | BLOCKER: Typography contract not met — 7 sizes in use (including 12 arbitrary `text-[10px]`/`text-[11px]` overrides) vs 4 declared, 4 weights (`500/600/700/900`) vs 2 declared (`400/600`), and 20px Heading / 48px Display / 14px Body roles are missing or mismatched. |
| 5. Spacing | 2/4 | WARNING: Zero arbitrary `[px]`/`[rem]` values and solid outer grid spacing (`p-6`, `gap-6`), but 34 instances of 10 fractional `.5` classes (`2px`, `6px`, `10px`, `14px`) violate the strict 4px-multiple rule (`Exceptions: None`). |
| 6. Experience Design | 2/4 | WARNING: Drop-frame worker isolation and zero-presence bypass work well, but stopping the camera leaks stale confidence/runner-up/latency UI under `"Camera Standby"`, MediaPipe errors stay stuck on `"Loading Model..."`, and no `ErrorBoundary` exists. |

**Overall: 11/24**

---

## Top 3 Priority Fixes

1. **Enforce the 4-size / 2-weight Typography Contract and eliminate sub-12px arbitrary text (`BLOCKER`, Pillar 4)** — 12 instances of `text-[10px]`/`text-[11px]` harm legibility and 3 of 4 UI-SPEC typographic roles (`14px/400` Body, `20px/600` Heading, `48px/600` Display) are replaced by undeclared sizes/weights (`text-lg font-bold`, `text-3xl font-bold`, `text-6xl font-black`) — Update `App.tsx`, `LiveAlphabetCard.tsx`, and `LatencyBadge.tsx` to use strictly `text-xs font-semibold` (12px/600 Label), `text-sm font-normal` (14px/400 Body), `text-xl font-semibold` (20px/600 Heading on `h1`), and `text-5xl font-semibold` (48px/600 Display on the predicted glyph), adding `tabular-nums` to `LatencyBadge.tsx:19`.
2. **Reset classifier state on camera stop, surface MediaPipe init errors, and add `ErrorBoundary` + `CameraFeed` standby CTA (`WARNING`, Pillar 6)** — Stopping the camera (`enabled = false`) terminates the worker without resetting `useAlphabetClassifier` state, leaving the stale confidence bar, runner-ups, and latency badge visible under `"Camera Standby"`; meanwhile `App.tsx` ignores `useHandLandmarker().error`, trapping the header badge on `"Loading Model..."` permanently on failure — Reset `state` to `{ isReady: false, error: null, result: INITIAL_IDLE_RESULT }` in `useAlphabetClassifier.ts:245-249`, guard runner-ups/latency in `LiveAlphabetCard.tsx` when `isCameraActive === false`, surface `useHandLandmarker().error` in `App.tsx:47-53,128-137`, wrap `<App />` in an `ErrorBoundary`, and render the `"Start Camera Feed"` standby overlay inside `CameraFeed.tsx` when `stream === null`.
3. **Fix mobile/tablet header overflow, conditional card layout shift, invalid `bg-slate-850/80`, and UI-SPEC spacing/color/copy contracts (`WARNING`, Pillars 1, 2, 3, 5)** — Single-row flex bars overflow at 375px/768px, the conditional confidence bar shifts card height by 22px on hand entry/exit, `bg-slate-850/80` fails silently, 34 fractional `.5` spacing classes violate the 4px grid, and UI copy/accent usage diverge from `02-UI-SPEC.md` — Add `flex-wrap gap-2` to `App.tsx:109,120,162`, keep the `LiveAlphabetCard.tsx:117` progress-bar track mounted with an opacity/width transition, replace `bg-slate-850/80` (`App.tsx:279`) with `bg-slate-800/60`, convert all `.5` spacing utilities (`px-2.5`, `py-1.5`, `space-x-1.5`, etc.) to 4px multiples (`px-2`/`px-3`, `py-1`/`py-2`, `space-x-2`), restrict `indigo` accent to the 4 UI-SPEC slots, and reconcile CTA/state copy plus `LatencyBadge` FPS telemetry.

---

## Detailed Findings

### Pillar 1: Copywriting (2/4)

- **Classification:** WARNING — Although zero generic labels (`Submit`, `Click Here`, `OK`, `Cancel`, `Save`) appear in `frontend/src/App.tsx` or `frontend/src/components/*.tsx`, **10 of 11 declared Copywriting Contract entries** in `02-UI-SPEC.md:80-98` diverge from the implemented strings:
  - **Primary CTA (`02-UI-SPEC.md:84`):** Expected `"Start Camera Feed"`; implemented `"Start Feed"` at `frontend/src/App.tsx:210` (and absent from `CameraFeed.tsx`).
  - **Secondary CTA (`02-UI-SPEC.md:85`):** Expected `"Stop Camera Feed"`; implemented `"Stop Feed"` at `frontend/src/App.tsx:201`.
  - **Threshold Reset CTA (`02-UI-SPEC.md:86`):** Expected `"Reset Sensitivity Threshold"`; implemented `title="Reset sensitivity threshold to 70%"` and `aria-label="Reset sensitivity threshold to default"` at `frontend/src/components/SensitivitySlider.tsx:56-57`.
  - **Skeleton Toggle CTA (`02-UI-SPEC.md:87`):** Expected `"Toggle Skeleton Overlay"`; implemented `aria-label="Toggle skeleton overlay"`, `title="Hide skeleton overlay" | "Show skeleton overlay"`, and visible text `"Skeleton On"` / `"Skeleton Off"` at `frontend/src/App.tsx:175-179`.
  - **Mirror Toggle CTA (`02-UI-SPEC.md:88`):** Expected `"Toggle Mirrored View"`; implemented `aria-label="Toggle horizontal mirror"` and visible text `"Mirrored"` / `"Unmirrored"` at `frontend/src/App.tsx:187-191`.
  - **Device Select Label (`02-UI-SPEC.md:89`):** Expected `"Select Video Device"`; implemented `"Camera:"` and `aria-label="Select camera device"` at `frontend/src/components/DeviceSelector.tsx:30,37`.
  - **Empty & Idle States (`02-UI-SPEC.md:90-93,118`):** Expected `"No Hand Detected"` / `"Position hand within the webcam frame to initiate real-time ASL alphabet recognition."` for empty and `"Inference Engine Idle"` / `"Hands lowered or absent. Neural evaluation paused to preserve CPU resources."` for idle. Implemented a single collapsed `"IDLE"` / `"Position hand in camera frame"` at `frontend/src/components/LiveAlphabetCard.tsx:96-99`.
  - **Uncertain State (`02-UI-SPEC.md:94-95`):** Expected `"Uncertain Handshape"` / `"Handshape confidence is below the sensitivity threshold. Hold hand steady or adjust webcam lighting."`; implemented truncated `"UNCERTAIN"` / `"Handshape confidence below threshold"` at `frontend/src/components/LiveAlphabetCard.tsx:92-93`.
  - **Error State (`02-UI-SPEC.md:96,120`):** Expected `"Inference Engine Offline: WASM worker failed to evaluate neural network. Reload page or verify WebAssembly SIMD support in your browser."`; implemented raw error pass-through `` `Inference Error: ${error}` `` at `frontend/src/components/LiveAlphabetCard.tsx:80`. Also `StatusAlerts.tsx:49` uses `"Camera permission denied. Please enable camera access in browser settings."` instead of `"Camera access denied: Enable webcam permissions in browser address bar"` (`02-UI-SPEC.md:128`).
  - **Destructive Confirmation (`02-UI-SPEC.md:97`):** Expected confirmation copy `"Reset Threshold: Revert recognition sensitivity threshold to default 70%?"`; `SensitivitySlider.tsx:54` resets immediately without confirmation.
  - **Loading State (PASS):** `"Initializing WASM Engine..."` at `frontend/src/components/LiveAlphabetCard.tsx:88` matches `02-UI-SPEC.md:119`.
- **Telemetry & Internal Jargon Leaks:**
  - `frontend/src/components/LatencyBadge.tsx:24-26` renders `{displayLatency}ms • CPU WASM`, omitting both the `"Inference:"` prefix and the FPS readout declared in `02-UI-SPEC.md:106` (`"Inference: 3.2ms • 30 FPS • CPU WASM"`).
  - `frontend/src/App.tsx:116` (`"Phase 02: Static Alphabet Modeling & CPU Browser Inference"`) and `frontend/src/App.tsx:164` (`"Webcam Ingestion & Skeleton (LND-02)"`) expose internal milestone numbers and requirement IDs in user-facing headers.

### Pillar 2: Visuals (2/4)

- **Strengths:**
  - Desktop grid hierarchy (`lg:grid-cols-12`, 7-col camera left / 5-col recognition right at `frontend/src/App.tsx:159-270`) cleanly positions `LiveAlphabetCard` at eye level at the top of the right column with `SensitivitySlider` below and `NormalizationInspector` collapsed by default (`isInspectorOpen = false`, `App.tsx:43`).
  - Icon-only reset button (`frontend/src/components/SensitivitySlider.tsx:52-61`) and icon+text toggles (`App.tsx:168-192`) include `aria-label` and `title` attributes.
  - Runner-up cards are clamped to 3 slots with em-dash placeholders (`LiveAlphabetCard.tsx:56-57,146-154`), preventing multi-candidate expansion.
- **Findings (WARNINGs):**
  - **Mobile/Tablet Header & Toolbar Overflow (`App.tsx:109-156,162-214`):** `<header>` (`flex items-center justify-between`, line 109), its right status-badge container (`flex items-center space-x-4`, line 120), and the camera section header (`flex items-center justify-between`, line 162) lack `flex-wrap` and responsive stacking (`flex-col md:flex-row`). At 375px (mobile) and 768px (tablet), long non-wrapping pills (`Zero Video Streaming • On-Device RAM`, `MediaPipe Ready`, `Camera Live`) and 3 camera action buttons (`Skeleton On`, `Mirrored`, `Start Feed`) will collide with headings or force horizontal viewport overflow.
  - **22px Card Height Layout Shift (`LiveAlphabetCard.tsx:117-125`):** The confidence progress bar container is conditionally mounted only when `!isPureIdle && !error && isReady && confidence > 0`, adding `16px` (`space-y-4`) + `6px` (`h-1.5`) = `22px` of vertical card growth whenever a hand enters or exits the frame, violating `02-UI-SPEC.md:123` (layout shift prevention).
  - **Invalid Tailwind Utility Class (`App.tsx:279`):** The collapsible inspector toggle uses `bg-slate-850/80`, which does not exist in Tailwind CSS v3's default slate scale (`slate-800` / `slate-900` only) and `index.html:12` defines `extend: {}`, leaving the collapsed button without its intended surface contrast.
  - **Missing Standby Viewport Overlay (`CameraFeed.tsx:26-51`):** When `stream === null` (`cameraStatus === 'idle'`), `CameraFeed` renders an empty `bg-slate-900` box instead of the darkened standby canvas and `"Start Camera Feed"` overlay CTA required by `02-UI-SPEC.md:127`.
  - **Missing Live-Region & Progressbar Semantics (`LiveAlphabetCard.tsx:63,76,118`):** `LiveAlphabetCard` has `role="region"` without `aria-live="polite"` on the prediction glyph display, and the confidence bar (`data-testid="confidence-bar-container"`) lacks `role="progressbar"`, `aria-valuenow`, `aria-valuemin="0"`, and `aria-valuemax="100"`.
  - **Missing FPS Telemetry (`LatencyBadge.tsx:18-27`):** Displays `ms • CPU WASM` without the declared FPS metric (`30 FPS`).

### Pillar 3: Color (2/4)

- **Class Usage Audit (`App.tsx` + `components/*.tsx`):**
  - `text-primary` / `bg-primary` / `border-primary` occurrences: `0` (uses explicit Tailwind palette classes per `02-UI-SPEC.md`).
  - Surface foundation (`slate-950` `#020617` dominant canvas, `slate-900` `#0f172a` cards, `slate-800` `#1e293b` borders): `slate-400` (18), `border-slate-800` (11), `text-slate-600` (9), `text-slate-300` (8), `border-slate-800/80` (7), `bg-slate-800` (7), `bg-slate-950/60` (5), `bg-slate-900` (3), `bg-slate-950` (2).
  - Indigo accent occurrences: `13` total across 6 files (`text-indigo-400`: 5, `text-indigo-300`: 4, `bg-indigo-600`: 2, `bg-indigo-950/80`, `bg-indigo-950`, `bg-indigo-900`, `bg-indigo-500`, `border-indigo-800`, `border-indigo-700`, `ring-indigo-500`, `accent-indigo-500`, `shadow-indigo-500/30`, `shadow-indigo-600/30`).
  - Hardcoded hex/rgb values: `5` in `frontend/src/index.css:12-13,29-33` (`#020617`, `#f8fafc`, `#0f172a`, `#1e293b`, `rgb(0 0 0 / 0.5)`) and `5` in `frontend/src/components/SkeletonOverlay.tsx:122-124` (`#10b981`, `#06b6d4`, `#34d399`, `#22d3ee`, `#ffffff` for Canvas 2D stroke/fill).
- **Findings (WARNINGs):**
  - **Accent Leakage Outside Declared Reservation (`02-UI-SPEC.md:66-70`):** UI-SPEC restricts `#4f46e5` (`indigo`) strictly to (1) Start Camera Feed CTA + focus ring, (2) active `SensitivitySlider` thumb & filled track, (3) Normalization Inspector `128 floats` badge text/border, and (4) `DeviceSelector` focus ring. Code applies `indigo` to **9 unreserved elements**: `ASL` logo tile (`App.tsx:111`), active `Skeleton On` toggle (`App.tsx:172`), Inspector header `Activity` icon (`App.tsx:283`), `Float32Array(128)` text (`App.tsx:397`), `LiveAlphabetCard` header `Activity` icon (`LiveAlphabetCard.tsx:69`), `LatencyBadge` `Cpu` icon (`LatencyBadge.tsx:23`), `SensitivitySlider` `Sliders` icon and `70%` readout (`SensitivitySlider.tsx:34,36`), and `StatusAlerts` `Info` icon (`StatusAlerts.tsx:81`).
  - **Missing Slider Track Fill & Wrong Shade (`SensitivitySlider.tsx:50`):** Uses native `accent-indigo-500` (`#6366f1`, not `#4f46e5` `indigo-600`) over a plain `bg-slate-800` track with no filled active progress track; meanwhile `Start Feed` (`App.tsx:207`) omits the declared active focus ring (`focus:ring-2 focus:ring-indigo-500`).
  - **Destructive Color Deviation (`02-UI-SPEC.md:64,76`):** `Stop Feed` (`App.tsx:198`) uses subdued `bg-rose-900/60 border-rose-700 text-rose-200` rather than `#e11d48` (`bg-rose-600` / `border-rose-600`), and `StatusAlerts.tsx:45,56,67` error banners use `border-rose-700/80` instead of `rose-600`.
  - **Semantic Status Collision & Runner-Up Deviation:** Header badges (`App.tsx:122,130`) reuse `emerald` and `cyan`, which represent Right hand / High confidence and Left hand / Moderate confidence elsewhere in the dashboard. Also moderate-confidence runner-up pills (`LiveAlphabetCard.tsx:136`) stay `bg-slate-950/70` rather than `cyan-950` (`02-UI-SPEC.md:74`).
  - **Invalid Token (`App.tsx:279`):** `bg-slate-850/80` produces no background color in Tailwind v3.

### Pillar 4: Typography (1/4)

- **Size & Weight Distribution (`App.tsx` + `components/*.tsx`):**
  - **7 Distinct Font Sizes Found (vs 4 declared in `02-UI-SPEC.md:48-53`: `12px, 14px, 20px, 48px`):**
    - `text-[10px]` (10px — undeclared arbitrary): `2` (`App.tsx:379,385`)
    - `text-[11px]` (11px — undeclared arbitrary): `10` (`App.tsx:303,353,374,394`, `LatencyBadge.tsx:19`, `LiveAlphabetCard.tsx:93,98,129,141,149`)
    - `text-xs` (12px — Label): `25` (overloaded onto body/helper/error text as well as labels)
    - `text-sm` (14px — Body): `4` (misused on section/card headings at `App.tsx:163,284`, `LiveAlphabetCard.tsx:70`, `DeviceSelector.tsx:27`, with 0 uses for body copy)
    - `text-lg` (18px — undeclared): `1` (`App.tsx:115` `<h1>`, violating declared `20px` Heading)
    - `text-3xl` (30px — undeclared): `2` (`LiveAlphabetCard.tsx:92,97` `UNCERTAIN`/`IDLE`)
    - `text-6xl` (60px — undeclared): `1` (`LiveAlphabetCard.tsx:104` glyph, violating declared `48px` Display)
  - **4 Distinct Font Weights Found (vs 2 declared in `02-UI-SPEC.md:48-53`: `400, 600`):**
    - `font-normal` (400): `0` explicit classes
    - `font-medium` (500 — undeclared): `9`
    - `font-semibold` (600 — declared): `8`
    - `font-bold` (700 — undeclared): `12`
    - `font-black` (900 — undeclared): `1` (`LiveAlphabetCard.tsx:104`)
  - **Font Families:** `font-mono` (`13`), `font-sans` (`1`).
- **Findings (BLOCKER):**
  - **Contract Violation Across 3 of 4 Typographic Roles:** `02-UI-SPEC.md:48-53` declares a strict 4-role scale (`Label 12px/600`, `Body 14px/400`, `Heading 20px/600`, `Display 48px/600`). In the implementation, `Heading (20px/600)` and `Display (48px/600)` are completely unused (`h1` is `text-lg font-bold` 18px/700; glyph is `text-6xl font-black` 60px/900; `IDLE`/`UNCERTAIN` are `text-3xl font-bold` 30px/700), `Body (14px/400)` is replaced everywhere by `12px`/`11px` text, and `12` arbitrary micro-pixel overrides (`text-[10px]`, `text-[11px]`) fall below accessible reading thresholds. This fails both the UI-SPEC contract and the abstract standard (>4 sizes and >2 weights).
  - **Missing `tabular-nums` (`LatencyBadge.tsx:19`):** `02-UI-SPEC.md:125` specifies fixed-format tabular numbers (`font-mono` `text-xs`) for the CPU telemetry pill; `LatencyBadge` uses `text-[11px]` without `tabular-nums`.

### Pillar 5: Spacing (2/4)

- **Spacing Class Distribution (`App.tsx` + `components/*.tsx`):**
  - Arbitrary `[px]`/`[rem]` values: `0`.
  - Compliant 4px-scale classes: `space-x-2` (9), `py-1` (9), `px-4` (5), `space-y-4` (4), `space-y-2` (4), `px-2` (4), `py-2` (3), `mt-1` (3), `space-y-1` (2), `pt-1` (2), `space-x-4` (1), `py-4` (1), `px-6` (1), `pt-2` (1), `p-6` (1), `p-2` (1), `p-1` (1), `mb-1` (1), `gap-6` (1), `gap-2` (1).
  - **Non-multiple-of-4 fractional `.5` classes (`34` occurrences across `10` distinct classes):**
    - `space-x-1.5` (`6px`): `7` (`App.tsx:122,171,186,198,207`, `DeviceSelector.tsx:28`, `LatencyBadge.tsx:19`)
    - `space-x-2.5` (`10px`): `5` (`App.tsx:282`, `SensitivitySlider.tsx:39`, `StatusAlerts.tsx:45,56,67`)
    - `px-2.5` (`10px`): `5` (`App.tsx:171,186`, `DeviceSelector.tsx:39`, `LatencyBadge.tsx:19`, `LiveAlphabetCard.tsx:109`)
    - `py-1.5` (`6px`): `4` (`LiveAlphabetCard.tsx:136,149`, `StatusAlerts.tsx:34,78`)
    - `p-2.5` (`10px`): `4` (`App.tsx:357,363,378,384`)
    - `px-3.5` (`14px`): `3` (`SensitivitySlider.tsx:27`, `StatusAlerts.tsx:34,78`)
    - `space-y-1.5` (`6px`): `2` (`LiveAlphabetCard.tsx:128`, `App.tsx:394`)
    - `py-0.5` (`2px`): `2` (`App.tsx:287`, `LiveAlphabetCard.tsx:109`)
    - `py-3.5` (`14px`): `1` (`App.tsx:279`)
    - `py-2.5` (`10px`): `1` (`SensitivitySlider.tsx:27`)
  - **Off-scale 4px multiples (`16` occurrences not in `{4, 8, 16, 24, 32, 48, 64}`):** `px-3` (5), `gap-3` (3), `space-x-3` (2), `p-5` (2), `p-3` (2), `px-5` (1), `pb-3` (1).
- **Findings (WARNING):**
  - `02-UI-SPEC.md:30-42` explicitly requires *"Declaring values (must be multiples of 4) ... Exceptions: None"*. Having 34 instances of `2px`/`6px`/`10px`/`14px` spacing across every UI component and 16 instances of `12px`/`20px` padding/gaps breaks vertical rhythm consistency, especially between `LiveAlphabetCard` (`p-5`), `SensitivitySlider` (`px-3.5 py-2.5`), and `NormalizationInspector` (`px-5 py-3.5` header / `p-5` body). Also `<main>` (`App.tsx:159`) uses `p-6` (24px) rather than `2xl`/`3xl` (48px/64px) outer padding on wide viewports.

### Pillar 6: Experience Design (2/4)

- **State & Interaction Coverage Analysis:**
  - **Loading states:** Present for MediaPipe (`App.tsx:131-136`) and ONNX worker (`LiveAlphabetCard.tsx:86-89`), though `LiveAlphabetCard` renders pulsing text only rather than a pulsing skeleton placeholder (`02-UI-SPEC.md:119`).
  - **Empty/Idle states:** Handled via zero-presence bypass (`useAlphabetClassifier.ts:143-152`, `inference.worker.ts:174-186`), `DeviceSelector.tsx:41-44`, and `LiveAlphabetCard.tsx:95-99`, though `CameraFeed.tsx` lacks a standby view (`02-UI-SPEC.md:127`) and `'nothing'` predictions with `confidence > 0` trigger the `"UNCERTAIN"` branch (`LiveAlphabetCard.tsx:49-53`) with misleading `"Handshape confidence below threshold"` copy even when `'nothing'` confidence is `>= 0.70`.
  - **Disabled states:** `DeviceSelector` (`disabled || devices.length === 0`), `SensitivitySlider` range (`disabled={!isClassifierReady}`), and reset button (`disabled || Math.abs(value - 0.70) < 1e-4`) properly gate interaction.
- **Findings (WARNINGs):**
  - **Stale Recognition UI After Stopping Camera (`useAlphabetClassifier.ts:231-249`, `LiveAlphabetCard.tsx:77-85,117-155`):** When the user stops the camera (`isStreaming` / `enabled` flips `true -> false`), the `useEffect` cleanup calls `controller.terminate()`, **without resetting React `state` (`isReady`, `error`, `result`)**. Consequently, `LiveAlphabetCard` shows `"Camera Standby"` in the upper glyph box while leaving the **previous confidence progress bar, previous top-3 runner-ups, and previous latency reading** rendered below it — and if an inference error existed beforehand, `error` (checked on line 77 before `isCameraActive === false` on line 82) masks `"Camera Standby"` completely.
  - **Swallowed MediaPipe Initialization Error (`App.tsx:47-53,128-137`):** `useHandLandmarker` returns `error` (`useHandLandmarker.ts:24,259`), but `App.tsx` never destructures or renders it. If `hand_landmarker.task` or MediaPipe WASM initialization fails, `isLandmarkerReady` stays `false` and the navbar pill stays trapped on `"Loading Model..."` indefinitely with zero diagnostic feedback.
  - **Missing React `ErrorBoundary`:** Neither `frontend/src/main.tsx` nor `frontend/src/App.tsx` wraps the app in an `ErrorBoundary`; any synchronous exception in camera, canvas, or Web Worker initialization crashes the tree to an unstyled fallback.
  - **Missing Keyboard Focus Rings on Action Buttons (`App.tsx:168-212,276`):** `DeviceSelector.tsx:39` implements `focus:outline-none focus:ring-2 focus:ring-indigo-500`, whereas none of the toolbar/accordion `<button>` controls define explicit `focus-visible:ring-*` indicators.
  - **Runtime Tailwind CDN Dependency (`frontend/index.html:8`, `frontend/dist/assets/index-COfpxL8n.css`):** Production CSS leaves `@tailwind base; @tailwind components; @tailwind utilities;` uncompiled and relies on `<script src="https://cdn.tailwindcss.com"></script>`, causing total styling failure in offline/air-gapped environments (contradicting `STACK.md` Variant 3 and local-asset principles).

---

## Files Audited

- `frontend/index.html`
- `frontend/package.json`
- `frontend/vite.config.ts`
- `frontend/src/index.css`
- `frontend/src/main.tsx`
- `frontend/src/App.tsx`
- `frontend/src/components/LiveAlphabetCard.tsx`
- `frontend/src/components/SensitivitySlider.tsx`
- `frontend/src/components/LatencyBadge.tsx`
- `frontend/src/components/CameraFeed.tsx`
- `frontend/src/components/DeviceSelector.tsx`
- `frontend/src/components/StatusAlerts.tsx`
- `frontend/src/components/SkeletonOverlay.tsx`
- `frontend/src/hooks/useAlphabetClassifier.ts`
- `frontend/src/hooks/useHandLandmarker.ts`
- `frontend/src/hooks/useWebcam.ts`
- `frontend/src/types/inference.ts`
- `frontend/src/workers/inference.worker.ts`
- `frontend/src/__tests__/LiveAlphabetCard.test.tsx`
- `frontend/src/__tests__/SensitivityControls.test.tsx`
- `frontend/src/__tests__/dashboardIntegration.test.tsx`
