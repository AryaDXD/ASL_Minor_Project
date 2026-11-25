---
phase: "02"
slug: "static-alphabet-modeling-cpu-browser-inference"
status: verified
# threats_open = count of OPEN threats at or above workflow.security_block_on severity (the blocking gate)
threats_open: 0
asvs_level: 1
created: "2026-11-25"
---

# Phase 02 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| Dataset Files → Extraction Script | Offline Kaggle ASL Alphabet images parsed via MediaPipe Tasks Vision | `.jpg`/`.jpeg`/`.png` image files → 128-float landmark tensors |
| Python PyTorch → ONNX Serialization | Trained weights & graph serialized to ONNX Opset 17 | `float32` tensors, model weights (`weights_only=True`), canonical class JSON |
| React Main Thread → Web Worker Thread | Normalized landmark tensor transferred via `postMessage` | 128-float `Float32Array`, threshold scalar |
| Web Worker → WASM Memory Buffer | Validated `Float32Array(128)` wrapped into `ort.Tensor` on local `/wasm/` runtime | Heap-allocated tensor evaluated by local WASM SIMD |
| Model Prediction → UI State | Predicted class labels and probabilities bound into React JSX | Pure text nodes (labels, numeric confidence scores) |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-02-01 | Tampering | `scripts/extract_landmarks.py` | medium | mitigate | `extract_dataset` verifies `class_folder.exists()` and restricts inputs to `.jpg`/`.jpeg`/`.png`; `extract_features_from_image` catches decode failures, enforces `FEATURE_VECTOR_SIZE` (128 floats via `normalize_frame`), and discards failed/empty active frames. | closed |
| T-02-02 | Tampering | `src/asl/models/alphabet_mlp.py` & `scripts/train_alphabet.py` | medium | mitigate | `train_alphabet.py` enforces `torch.isfinite(loss)` per batch, clips gradients (`max_norm=5.0`), checks `torch.isfinite(param).all()` per optimizer step and prior to `torch.save`, and asserts `macro_f1 >= 0.90` on the unseen test partition. | closed |
| T-02-03 | Tampering | `scripts/export_onnx.py` & `frontend/public/models/alphabet_mlp.onnx` | high | mitigate | Loads checkpoint with `weights_only=True`, validates ONNX graph via `onnx.checker.check_model`, and verifies CPU `onnxruntime` numerical parity (`max_diff < 1e-5`, measured `5.72e-06`) across 50 CPU test vectors. | closed |
| T-02-SC (PyPI) | Tampering | `pyproject.toml` & `requirements-lock.txt` | high | mitigate | `pyproject.toml` pins all 7 Phase 02 runtime packages (`numpy==2.5.5`, `torch==2.15.0`, `mediapipe==1.2.3`, `opencv-python==5.1.0.95`, `onnx==1.23.2`, `onnxruntime==1.32.0`, `scikit-learn==1.9.1`) plus `pytest==9.2.0`; `requirements-lock.txt` records exact pins and `--hash=sha256:` digests for all 62 resolved packages. | closed |
| T-02-04 | Denial of Service | `frontend/src/workers/inference.worker.ts` | high | mitigate | Validates `!(tensor instanceof Float32Array) || tensor.length !== 128` and emits `ERROR` before constructing `new ort.Tensor('float32', tensor, [1, 128])`. | closed |
| T-02-05 | Denial of Service | `frontend/src/hooks/useAlphabetClassifier.ts` | high | mitigate | Enforces non-blocking drop-frame backpressure via `AlphabetClassifierController.isBusy`, dropping intermediate frames while evaluating and resetting on `RESULT`, `ERROR`, `onerror`, and `terminate()`. | closed |
| T-02-06 | Tampering | `frontend/src/workers/inference.worker.ts` | medium | mitigate | Hardware zero-presence bypass (`isZeroPresence`) short-circuits when indices 63 and 127 are `0.0`; `rankCandidates` maps `'nothing'` and sub-threshold confidence to Idle (`predictedLabel: null`). | closed |
| T-02-SC (npm) | Tampering | `frontend/package.json` (`onnxruntime-web`) & `frontend/vite.config.ts` | high | mitigate | `onnxruntime-web` pinned (`1.31.1` with SHA-512 integrity in `frontend/package-lock.json`); worker sets `ort.env.wasm.wasmPaths = '/wasm/'` and `numThreads = 1` serving local assets; `wasmStaticServer` in `frontend/vite.config.ts` confines `/wasm/` requests to `public/wasm/` with traversal, symlink/file-type, and extension checks. | closed |
| T-02-07 | Tampering | `frontend/src/components/LiveAlphabetCard.tsx` | medium | mitigate | All error messages, predicted labels, and runner-up labels bind strictly as JSX text child nodes with zero `dangerouslySetInnerHTML`, `innerHTML`, `outerHTML`, or `eval(` usage. | closed |
| T-02-08 | Denial of Service | `frontend/src/App.tsx` & `LiveAlphabetCard.tsx` | medium | mitigate | `App.tsx` memoizes handlers with `useCallback` and `handleThresholdChange` epsilon gating (`< 1e-4`), memoizes frame derivations via `useMemo`, and `LiveAlphabetCard.tsx` clamps `runnerUps` to `slice(0, 3)`. | closed |
| T-02-SC (UI npm) | Tampering | `frontend/package.json` (`lucide-react`, `react`, `react-dom`) | high | mitigate | Approved official packages pinned via SHA-512 hashes in `frontend/package-lock.json`. | closed |

*Status: open · closed · open — below high threshold (non-blocking)*
*Severity: critical > high > medium > low — only open threats at or above workflow.security_block_on count toward threats_open*
*Disposition: mitigate (implementation required) · accept (documented risk) · transfer (third-party)*

---

## Accepted Risks Log

No accepted risks.

---

## Security Audit Trail

| Audit Date | Threats Total | Closed | Open | Run By |
|------------|---------------|--------|------|--------|
| 2026-11-25 | 11 | 8 | 3 (1 high blocking, 2 medium) | gsd-security-auditor (initial pass) |
| 2026-11-25 | 11 | 11 | 0 | gsd-security-auditor (post-remediation `5aa3b74`) |

### Post-Plan Additions Audited (`unregistered_flag` — Closed)
- **`frontend/vite.config.ts` (`wasmStaticServer`):** Confined `/wasm/` middleware strictly inside `path.resolve(__dirname, 'public', 'wasm')` with `decodeURIComponent` validation, `startsWith(wasmDir + path.sep)` path-traversal check (`403`), regular-file check (`404`), and `.wasm`/`.mjs`/`.js` extension allowlist (`403`).
- **`scripts/test_webcam.py`:** Verified local-only camera capture (`cv2.VideoCapture(0)`), startup existence checks (`MODEL_PATH`, `CLASSES_PATH`, `LANDMARKER_PATH`), class/logit length parity check, and `try...finally` camera teardown.

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed
- [x] `status: verified` set in frontmatter

**Approval:** verified 2026-11-25
