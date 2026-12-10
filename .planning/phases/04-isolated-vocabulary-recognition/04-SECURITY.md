---
phase: "04"
slug: "isolated-vocabulary-recognition"
status: verified
threats_open: 0
asvs_level: 1
created: "2026-12-11"
---

# Phase 04 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| Video/JSON → Extractor | Offline `WLASL_v0.3.json` and `.mp4` frames enter `extract_wlasl_landmarks.py` | Local video frames & annotation JSON |
| `.npz`/`.pth` → Trainer/Exporter | Serialized dataset archives and model checkpoints loaded by `train_wlasl.py` and `export_wlasl_onnx.py` | Float32 trajectory arrays & PyTorch state dicts |
| Main Thread → Web Worker | `CLASSIFY_CLIP` `Float32Array` (4480 floats) crosses `postMessage` into WASM ORT session | Normalized trajectory tensor (140 floats × 32 frames) |
| Clip Buffer → `clipResampler.ts` | Variable-length `(N, 128)` and `(N, 8)` arrays enter resampling math | Normalized hand landmarks & wrist anchors |
| Keyboard/Pointer → `usePushToSign` | Global `Spacebar` and pointer press-and-hold events trigger clip recording | Browser UI input events |
| Worker Output → `VocabularyCard` | Predicted glosses and error strings rendered in DOM | Class strings, probabilities, rejection reasons |
| Browser Memory → Network | Camera frames and landmark buffers must stay strictly local (`DEP-03`) | Zero outbound video/landmark transmission |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-04-01 | Denial of Service | `src/asl/features/clip_resampler.py` | medium | mitigate | Validates tensor shapes (`128`, `8`), `target_length >= 2`, and `np.all(np.isfinite(...))` raising `ValueError` before resampling (`lines 26-39`) | closed |
| T-04-02 | Tampering | `scripts/train_wlasl.py`, `scripts/export_wlasl_onnx.py` | high | mitigate | Enforces `allow_pickle=False` on all `np.load` calls (`train_wlasl.py:46,180`) and `weights_only=True` on `torch.load` (`export_wlasl_onnx.py:75`) | closed |
| T-04-03 | Information Disclosure | `scripts/prepare_wlasl_data.py` | medium | mitigate | Enforces `GroupShuffleSplit` by `signer_id` strictly prior to `mirror_sequence` augmentation (`lines 131-188`) | closed |
| T-04-04 | Denial of Service | `frontend/src/features/clipResampler.ts`, `frontend/src/workers/inference.worker.ts` | medium | mitigate | Validates `Float32Array` lengths (`128`, `8`, `4480`) and `Number.isFinite` on every element before WASM execution (`clipResampler.ts:12,31-54`, `inference.worker.ts:278`) | closed |
| T-04-05 | Denial of Service | `frontend/src/features/vocabGating.ts`, `frontend/src/workers/inference.worker.ts` | low | mitigate | Clamps `p > 1e-12` (`PROB_EPSILON`) in `computeNormalizedEntropy` (`vocabGating.ts:20-24`) and guards `sum || 1.0` in `softmax` (`inference.worker.ts:44-53`) | closed |
| T-04-06 | Denial of Service | `frontend/src/hooks/usePushToSign.ts` | medium | mitigate | Caps clip buffer at `MAX_CLIP_FRAMES = 120` (`line 173`) and cancels active recording on `window.blur` (`lines 224-232`), mode switch, and `enabled=false` (`lines 157-163`) | closed |
| T-04-07 | Tampering | `frontend/src/components/VocabularyCard.tsx` | low | mitigate | Renders all glosses, runner-ups, and human-readable reasons strictly as escaped JSX text nodes (no `dangerouslySetInnerHTML`) | closed |
| T-04-08 | Information Disclosure | All Phase 4 frontend modules | high | mitigate | Audits all Phase 4 frontend modules (`clipResampler.ts`, `vocabGating.ts`, `usePushToSign.ts`, `ModeSwitcher.tsx`, `PushToSignButton.tsx`, `VocabularyCard.tsx`) in `privacy.test.ts` static + runtime network spy gate (`3/3` passed) | closed |
| T-04-SC | Tampering | Python/npm dependencies | high | accept | No new PyPI or npm packages introduced in Phase 4 (`pyproject.toml` and `frontend/package.json` unchanged) | closed |

*Status: open · closed · open — below high threshold (non-blocking)*
*Severity: critical > high > medium > low — only open threats at or above workflow.security_block_on count toward threats_open*
*Disposition: mitigate (implementation required) · accept (documented risk) · transfer (third-party)*

---

## Accepted Risks Log

| Risk ID | Threat Ref | Rationale | Accepted By | Date |
|---------|------------|-----------|-------------|------|
| R-04-SC | T-04-SC | Phase 4 introduces no new PyPI or npm dependencies; existing pinned `requirements-lock.txt` and `package-lock.json` remain unchanged. | Phase 4 Plan Sign-off | 2026-12-11 |

---

## Security Audit Trail

| Audit Date | Threats Total | Closed | Open | Run By |
|------------|---------------|--------|------|--------|
| 2026-12-11 | 9 | 9 | 0 | gsd-secure-phase (L1 verification) |

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed
- [x] `status: verified` set in frontmatter

**Approval:** verified 2026-12-11
