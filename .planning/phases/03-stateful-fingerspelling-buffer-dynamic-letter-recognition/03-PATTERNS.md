# Phase 03: Stateful Fingerspelling Buffer & Dynamic Letter Recognition - Pattern Map

**Mapped:** 2026-11-25
**Files analyzed:** 43 (21 new files, 22 modified files)
**Analogs found:** 41 / 43 (39 exact / role-match codebase analogs + 2 greenfield browser modules documented under `## No Analog Found`)

All codebase analogs listed below were verified git-tracked via `git ls-files`.

---

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `src/asl/features/__init__.py` *(Modified)* | config | request-response | `src/asl/features/__init__.py` | exact |
| `src/asl/features/trajectory.py` | utility | transform | `src/asl/features/normalization.py` | exact |
| `src/asl/models/__init__.py` *(Modified)* | config | request-response | `src/asl/models/__init__.py` | exact |
| `src/asl/models/dynamic_jz.py` | model | transform | `src/asl/models/alphabet_mlp.py` | exact |
| `scripts/record_dynamic_letters.py` | utility | file-I/O / streaming | `scripts/test_webcam.py` | exact |
| `scripts/prepare_dynamic_data.py` | utility | batch / file-I/O | `scripts/extract_landmarks.py` | exact |
| `scripts/train_dynamic.py` | service | batch | `scripts/train_alphabet.py` | exact |
| `scripts/export_dynamic_onnx.py` | service | transform / file-I/O | `scripts/export_onnx.py` | exact |
| `tests/fixtures/trajectory_golden.json` | config | file-I/O | `tests/fixtures/normalization_golden.json` | exact |
| `tests/test_trajectory_parity.py` | test | transform | `tests/test_normalization_parity.py` | exact |
| `tests/test_dynamic_model.py` | test | batch | `tests/test_alphabet_model.py` | exact |
| `tests/test_dynamic_onnx_export.py` | test | file-I/O | `tests/test_onnx_export.py` | exact |
| `frontend/public/models/dynamic_jz_classes.json` | config | file-I/O | `frontend/public/models/alphabet_classes.json` | exact |
| `frontend/src/types/inference.ts` *(Modified)* | model | transform | `frontend/src/types/inference.ts` | exact |
| `frontend/src/features/normalization.ts` *(Modified)* | utility | transform | `frontend/src/features/normalization.ts` | exact |
| `frontend/src/features/trajectory.ts` | utility | transform | `frontend/src/features/normalization.ts` | exact |
| `frontend/src/features/sequenceDecoder.ts` | service | event-driven | `frontend/src/hooks/useAlphabetClassifier.ts` | role-match |
| `frontend/src/features/bufferControls.ts` | utility | event-driven | `frontend/src/hooks/useAlphabetClassifier.ts` | role-match |
| `frontend/src/features/audioCue.ts` | utility | event-driven | *None (Web Audio API)* | no-analog |
| `frontend/src/workers/inference.worker.ts` *(Modified)* | service | event-driven / transform | `frontend/src/workers/inference.worker.ts` | exact |
| `frontend/src/hooks/useAlphabetClassifier.ts` *(Modified)* | hook | streaming / event-driven | `frontend/src/hooks/useAlphabetClassifier.ts` | exact |
| `frontend/src/hooks/useFingerspellingBuffer.ts` | hook | event-driven | `frontend/src/hooks/useAlphabetClassifier.ts` | exact |
| `frontend/src/components/ErrorBoundary.tsx` | component | event-driven | *None (Class ErrorBoundary)*; UI fallback mirrors `frontend/src/components/LiveAlphabetCard.tsx` | no-analog |
| `frontend/src/components/FingerspellingBuffer.tsx` | component | event-driven | `frontend/src/components/LiveAlphabetCard.tsx` | role-match |
| `frontend/src/components/DecoderControls.tsx` | component | event-driven | `frontend/src/components/SensitivitySlider.tsx` | exact |
| `frontend/src/components/LiveAlphabetCard.tsx` *(Modified)* | component | event-driven | `frontend/src/components/LiveAlphabetCard.tsx` | exact |
| `frontend/src/components/CameraFeed.tsx` *(Modified)* | component | streaming | `frontend/src/components/CameraFeed.tsx` | exact |
| `frontend/src/components/LatencyBadge.tsx` *(Modified)* | component | transform | `frontend/src/components/LatencyBadge.tsx` | exact |
| `frontend/src/components/SensitivitySlider.tsx` *(Modified)* | component | event-driven | `frontend/src/components/SensitivitySlider.tsx` | exact |
| `frontend/src/components/StatusAlerts.tsx` *(Modified)* | component | event-driven | `frontend/src/components/StatusAlerts.tsx` | exact |
| `frontend/src/components/DeviceSelector.tsx` *(Modified)* | component | event-driven | `frontend/src/components/DeviceSelector.tsx` | exact |
| `frontend/src/App.tsx` *(Modified)* | component | event-driven | `frontend/src/App.tsx` | exact |
| `frontend/src/main.tsx` *(Modified)* | config | request-response | `frontend/src/main.tsx` | exact |
| `frontend/src/features/__tests__/trajectory.test.ts` | test | transform | `frontend/src/features/__tests__/normalization.test.ts` | exact |
| `frontend/src/features/__tests__/sequenceDecoder.test.ts` | test | event-driven | `frontend/src/features/__tests__/alphabetClassifier.test.ts` | exact |
| `frontend/src/features/__tests__/bufferControls.test.ts` | test | event-driven | `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` | exact |
| `frontend/src/__tests__/FingerspellingBuffer.test.tsx` | test | event-driven | `frontend/src/__tests__/LiveAlphabetCard.test.tsx` | exact |
| `frontend/src/workers/__tests__/inference.worker.test.ts` *(Modified)* | test | event-driven | `frontend/src/workers/__tests__/inference.worker.test.ts` | exact |
| `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` *(Modified)* | test | event-driven | `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` | exact |
| `frontend/src/__tests__/LiveAlphabetCard.test.tsx` *(Modified)* | test | event-driven | `frontend/src/__tests__/LiveAlphabetCard.test.tsx` | exact |
| `frontend/src/__tests__/SensitivityControls.test.tsx` *(Modified)* | test | event-driven | `frontend/src/__tests__/SensitivityControls.test.tsx` | exact |
| `frontend/src/__tests__/dashboardIntegration.test.tsx` *(Modified)* | test | event-driven | `frontend/src/__tests__/dashboardIntegration.test.tsx` | exact |
| `frontend/src/__tests__/privacy.test.ts` *(Modified)* | test | file-I/O | `frontend/src/__tests__/privacy.test.ts` | exact |

*(Note: `frontend/public/models/dynamic_jz.onnx` is an exported binary build artifact generated by `scripts/export_dynamic_onnx.py`, following the Phase 2 pattern of `scripts/export_onnx.py` -> `frontend/public/models/alphabet_mlp.onnx`.)*

---

## Pattern Assignments

### Python Features, Models, Scripts & Tests

#### `src/asl/features/__init__.py` (config, request-response)

**Analog:** `src/asl/features/__init__.py` (lines 1–4)

**Barrel Export Pattern:**
```python
"""ASL feature extraction and normalization modules."""
from .normalization import normalize_frame

__all__ = ["normalize_frame"]
```
Extend `__all__` to re-export trajectory helpers/constants (`build_trajectory_tensor`, `extract_hand_anchors`, `mirror_sequence`) alongside `normalize_frame`.

---

#### `src/asl/features/trajectory.py` (utility, transform)

**Analog:** `src/asl/features/normalization.py` (lines 1–117) and `scripts/extract_landmarks.py` (lines 54–88 for `mirror_normalized_tensor`)

**Imports & Constants Pattern** (`src/asl/features/normalization.py` lines 1–8):
```python
from typing import Any, Dict, List, Optional
import numpy as np

POINTS_PER_HAND = 21
FLOATS_PER_COORDINATE = 3
FLOATS_PER_HAND = 64
FEATURE_VECTOR_SIZE = 128
```

**Slot Selection & Rigid Palm Anchor Extraction Pattern** (`src/asl/features/normalization.py` lines 44–117):
```python
def _write_hand_slot(tensor: np.ndarray, offset: int, landmarks: List[Any]) -> None:
    p0 = landmarks[0]
    p9 = landmarks[9]

    p0_x = _get_coord(p0, "x")
    p0_y = _get_coord(p0, "y")
    p0_z = _get_coord(p0, "z")

    p9_x = _get_coord(p9, "x")
    p9_y = _get_coord(p9, "y")
    p9_z = _get_coord(p9, "z")

    dx9 = p9_x - p0_x
    dy9 = p9_y - p0_y
    dz9 = p9_z - p0_z

    d_palm = float(np.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9))
    scale = 1.0 / d_palm if d_palm > 1e-6 else 1.0
```
```python
    for hand in hands:
        landmarks = _get_landmarks(hand)
        if len(landmarks) != POINTS_PER_HAND:
            continue

        handedness = _get_handedness(hand)
        score = _get_score(hand)

        if handedness == "Left":
            if best_left is None or score > _get_score(best_left):
                best_left = hand
        elif handedness == "Right":
            if best_right is None or score > _get_score(best_right):
                best_right = hand
```
Copy `_get_coord`, `_get_landmarks`, and best-score Slot 0 (`Left`) / Slot 1 (`Right`) selection by importing/reusing helpers from `asl.features.normalization` so `extract_hand_anchors(hands) -> np.ndarray` (`float32` shape `(8,)`: `[L_x0, L_y0, L_z0, L_dPalm, R_x0, R_y0, R_z0, R_dPalm]`) never diverges from `normalize_frame`.

**Symmetric Mirroring Pattern** (`scripts/extract_landmarks.py` lines 54–88):
```python
def mirror_normalized_tensor(tensor: np.ndarray) -> np.ndarray:
    mirrored = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    slot0_present = bool(tensor[63] == 1.0)
    slot1_present = bool(tensor[127] == 1.0)

    # Slot 0 (Left Hand) mirrored into Slot 1 (Right Hand)
    if slot0_present:
        for i in range(POINTS_PER_HAND):
            src_base = i * FLOATS_PER_COORDINATE
            dst_base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
            mirrored[dst_base] = -tensor[src_base]          # Invert x
            mirrored[dst_base + 1] = tensor[src_base + 1]  # Preserve y
            mirrored[dst_base + 2] = tensor[src_base + 2]  # Preserve z
        mirrored[127] = np.float32(1.0)
```
Reuse `mirror_normalized_tensor` (or apply the exact `x -> -x` + Slot 0 <-> Slot 1 swap across all `T` frames on indices `0..127`) and mirror motion indices `128..139` identically (`[128..133] <-> [134..139]`, negating `x` velocity at `128`/`134` and `x` centered position at `131`/`137`).

---

#### `src/asl/models/__init__.py` (config, request-response)

**Analog:** `src/asl/models/__init__.py` (lines 1–5)

**Barrel Export Pattern:**
```python
"""ASL classification model architectures."""

from .alphabet_mlp import INPUT_DIM, NUM_CLASSES, AlphabetMLP

__all__ = ["AlphabetMLP", "NUM_CLASSES", "INPUT_DIM"]
```
Export `DynamicJZGRU`, `DYNAMIC_INPUT_DIM`, `DYNAMIC_NUM_CLASSES`, `DYNAMIC_SEQUENCE_LENGTH`, and `DYNAMIC_CLASSES` alongside `AlphabetMLP`.

---

#### `src/asl/models/dynamic_jz.py` (model, transform)

**Analog:** `src/asl/models/alphabet_mlp.py` (lines 1–47)

**Imports, Hyperparameter Constants & Module Pattern** (`src/asl/models/alphabet_mlp.py` lines 6–47):
```python
from typing import Tuple
import torch
import torch.nn as nn

INPUT_DIM: int = 128
NUM_CLASSES: int = 25  # 24 static letters (A-Y excluding J & Z) + 'nothing' (Idle)
DEFAULT_HIDDEN_DIMS: Tuple[int, int] = (256, 128)
DEFAULT_DROPOUT: float = 0.2


class AlphabetMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        num_classes: int = NUM_CLASSES,
        hidden_dims: Tuple[int, int] = DEFAULT_HIDDEN_DIMS,
        dropout_rate: float = DEFAULT_DROPOUT,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```
Copy uppercase config constants (`DYNAMIC_SEQUENCE_LENGTH = 24`, `DYNAMIC_INPUT_DIM = 140`, `DYNAMIC_NUM_CLASSES = 3`, `DEFAULT_HIDDEN_DIM = 64`, `DEFAULT_DROPOUT = 0.2`, `DYNAMIC_CLASSES = ["J", "Z", "Non-Dynamic"]`), save constructor args as instance attributes on `self`, and define `DynamicJZGRU` (`proj: Linear(140, 64) + ReLU + Dropout(0.2)`, `gru: nn.GRU(64, 64, num_layers=1, batch_first=True)`, `head: nn.Linear(64, 3)` returning `self.head(out[:, -1, :])`).

---

#### `scripts/record_dynamic_letters.py` (utility, file-I/O / streaming)

**Analog:** `scripts/test_webcam.py` (lines 1–145)

**MediaPipe Video Initialization & Capture Loop** (`scripts/test_webcam.py` lines 43–97, 129–142):
```python
    base_options = python.BaseOptions(model_asset_path=str(LANDMARKER_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    frame_timestamp_ms = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # NOTE: see coordinate alignment warning below!
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            frame_timestamp_ms += 33
            detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)
```
```python
            cv2.rectangle(frame, (10, 10), (w - 10, 85), (20, 20, 20), -1)
            cv2.rectangle(frame, (10, 10), (w - 10, 85), color, 2)
            cv2.putText(frame, status_text, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            ...
            cv2.imshow("...", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
```
**CRITICAL DIFFERENCE from `test_webcam.py:68`:** Browser `useHandLandmarker.ts` runs MediaPipe on the **unflipped** `<video>` element while `CameraFeed.tsx` flips only the display via CSS `scaleX(-1)`. Therefore `record_dynamic_letters.py` MUST feed the **unflipped** `frame` to `detector.detect_for_video` and flip ONLY the display copy (`display_frame = cv2.flip(frame, 1)`) for `cv2.imshow`. Also enforce CLI parsing (`parse_args()` from `scripts/extract_landmarks.py` lines 260–298) and write **anonymized landmark arrays only** (`frames_128`, `anchors_8`, `label`, `signer_id`, `take_id`) inside gitignored `data/raw/dynamic_letters/` — zero raw video frames (Security V8 / `DEP-03`).

---

#### `scripts/prepare_dynamic_data.py` (utility, batch / file-I/O)

**Analog:** `scripts/extract_landmarks.py` (lines 143–299)

**Leak-Free Split-Before-Augmentation & Compressed NPZ Pattern** (`scripts/extract_landmarks.py` lines 212–257):
```python
    # CR-01: Stratified Train (70%), Validation (15%), Test (15%) splits on SOURCE images BEFORE augmentation
    train_src, temp_src, train_lbl, temp_lbl = train_test_split(
        features_arr,
        labels_arr,
        test_size=0.30,
        random_state=seed,
        stratify=labels_arr,
    )

    val_src, test_src, val_lbl, test_lbl = train_test_split(
        temp_src,
        temp_lbl,
        test_size=0.50,
        random_state=seed,
        stratify=temp_lbl,
    )

    # Apply D-03 symmetric mirroring independently within each partition
    def augment_partition(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        aug_x, aug_y = [], []
        for tensor, label in zip(x, y):
            aug_x.append(tensor)
            aug_y.append(label)
            aug_x.append(mirror_normalized_tensor(tensor))
            aug_y.append(label)
        return np.array(aug_x, dtype=np.float32), np.array(aug_y, dtype=np.int64)
```
```python
    np.savez_compressed(train_path, features=train_x, labels=train_y, classes=classes_arr)
    np.savez_compressed(val_path, features=val_x, labels=val_y, classes=classes_arr)
    np.savez_compressed(test_path, features=test_x, labels=test_y, classes=classes_arr)
```
Adapt directly for dynamic sequences: load real source `'I'`/`'D'`/negative handshapes from `data/features/alphabet_*.npz` (`allow_pickle=False`, preserving existing train/val/test boundaries) + any recorded webcam clips from `data/raw/dynamic_letters/` (group-split by `signer_id`/`take_id` via `GroupShuffleSplit` or `StratifiedGroupKFold` BEFORE augmentation), synthesize/augment `(N, 24, 140)` sequences (`J`, `Z`, and hard-negative `Non-Dynamic` including `'I'`/`'D'` static jitter, lateral bounces, and partial strokes) independently per partition, and save `dynamic_train.npz`, `dynamic_val.npz`, `dynamic_test.npz` via `np.savez_compressed`.

---

#### `scripts/train_dynamic.py` (service, batch)

**Analog:** `scripts/train_alphabet.py` (lines 1–319)

**Safe Loading, Training Loop, Gradient Clipping & Serialization Pattern** (`scripts/train_alphabet.py` lines 26–35, 77–148, 255–282):
```python
def load_dataset_partition(npz_path: Path) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    if not npz_path.exists():
        raise FileNotFoundError(f"Feature archive not found at {npz_path}")

    data = np.load(npz_path, allow_pickle=False)
    features = torch.from_numpy(data["features"]).float()
    labels = torch.from_numpy(data["labels"]).long()
    classes = [str(c) for c in data["classes"]]
    return features, labels, classes
```
```python
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss encountered at epoch {epoch}: {loss.item()}")
            loss.backward()

            # Prevent exploding gradients (T-02-02 mitigation)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            for param_name, param in model.named_parameters():
                if not torch.isfinite(param).all():
                    raise ValueError(f"Non-finite parameter weights detected in '{param_name}' at epoch {epoch}")
```
```python
    # Assert all checkpoint weights are strictly finite before saving (T-02-02 mitigation)
    for param_name, param in model.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite weight detected in '{param_name}' prior to serialization"

    # Serialize PyTorch checkpoint
    checkpoint_path = models_dir / "alphabet_mlp.pth"
    torch.save(model.state_dict(), checkpoint_path)
```
Copy this exact structure for `DynamicJZGRU`: load `dynamic_{train,val,test}.npz` (`(N, 24, 140)`), train with `AdamW` + `CrossEntropyLoss` + gradient clipping + early stopping, evaluate `classification_report` + Macro-F1 + false-positive check on `'I'`/`'D'` static negatives, and write `data/models/dynamic_jz.pth` + `data/models/dynamic_jz_metrics.json`.

---

#### `scripts/export_dynamic_onnx.py` (service, transform / file-I/O)

**Analog:** `scripts/export_onnx.py` (lines 1–178)

**Project Root Path, Safe `weights_only=True` Load, Opset 17 Export & ORT Parity Pattern** (`scripts/export_onnx.py` lines 19–30, 80–132):
```python
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
```
```python
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.randn(1, INPUT_DIM, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_output_path))
    onnx.checker.check_model(onnx_model)

    ort_session = ort.InferenceSession(str(onnx_output_path), providers=["CPUExecutionProvider"])
    ...
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    assert max_diff < tolerance, f"PARITY FAILURE: max diff {max_diff} exceeds tolerance {tolerance}"

    with open(classes_json_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
```
Copy identically using `dummy_input = torch.randn(1, DYNAMIC_SEQUENCE_LENGTH, DYNAMIC_INPUT_DIM, dtype=torch.float32)` (`(1, 24, 140)`), `dynamo=False`, `opset_version=17`, outputting `frontend/public/models/dynamic_jz.onnx` and `frontend/public/models/dynamic_jz_classes.json`.

---

#### `tests/fixtures/trajectory_golden.json` (config, file-I/O)

**Analog:** `tests/fixtures/normalization_golden.json` (lines 1–60)

**JSON Golden Fixture Schema Pattern** (`tests/fixtures/normalization_golden.json` lines 1–16):
```json
{
  "version": "1.0",
  "tolerance": 1e-05,
  "cases": [
    {
      "name": "canonical_right_hand",
      "description": "Standard right hand with rigid palm distance",
      "input": [ ... ],
      "expected_output": [ ... ]
    }
  ]
}
```
Store deterministic multi-frame sequences (`frames` of `HandDetection[]` or `(frames_128, anchors_8)`) + `expected_trajectory` (`24x140` flattened or nested floats) and `tolerance: 1e-05` for shared Python & Vitest parity assertions.

---

#### `tests/test_trajectory_parity.py` (test, transform)

**Analog:** `tests/test_normalization_parity.py` (lines 1–149) and `tests/test_dataset_extraction.py` (lines 92–112)

**Golden Fixture Loading & Numeric Parity Pattern** (`tests/test_normalization_parity.py` lines 12–25, 133–149):
```python
FIXTURES_PATH = Path(__file__).parent / "fixtures" / "normalization_golden.json"


@pytest.fixture
def golden_data():
    with open(FIXTURES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
```
```python
def test_all_golden_cases_parity(golden_data):
    tolerance = golden_data.get("tolerance", 1e-5)
    for case in golden_data["cases"]:
        ...
        assert np.all(np.isfinite(tensor)), f"Non-finite values found in {case['name']}"
        max_diff = float(np.max(np.abs(tensor - expected)))
        assert (
            max_diff <= tolerance
        ), f"Case {case['name']} max difference {max_diff} exceeds tolerance {tolerance}"
```
Also copy double-mirror identity assertion (`mirror_sequence(mirror_sequence(seq))` via `np.testing.assert_allclose(..., atol=1e-6)` from `tests/test_dataset_extraction.py` lines 92–103) and zero-presence / degenerate-palm finite guards.

---

#### `tests/test_dynamic_model.py` (test, batch)

**Analog:** `tests/test_alphabet_model.py` (lines 1–80)

**Layer Construction, Batch Shape & Gradient Flow Pattern** (`tests/test_alphabet_model.py` lines 47–80):
```python
def test_alphabet_mlp_forward_shapes():
    model = AlphabetMLP()
    model.eval()

    for batch_size in [1, 4, 16, 64]:
        x = torch.randn(batch_size, INPUT_DIM, dtype=torch.float32)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (batch_size, NUM_CLASSES)
        assert out.dtype == torch.float32
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()
```
Adapt to `(batch_size, 24, 140)` -> `(batch_size, 3)`, verify finite gradients across `proj`, `gru`, and `head`, and verify synthetic dataset split isolation + static `'I'`/`'D'` negative accuracy.

---

#### `tests/test_dynamic_onnx_export.py` (test, file-I/O)

**Analog:** `tests/test_onnx_export.py` (lines 1–94)

**Skip-If-Missing, Graph Axis Check & ORT Parity Pattern** (`tests/test_onnx_export.py` lines 17–75, 88–94):
```python
def test_classes_json_specification():
    if not CLASSES_JSON_PATH.exists():
        pytest.skip("frontend/public/models/alphabet_classes.json not generated yet")
    with open(CLASSES_JSON_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)
```
```python
    onnx_model = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(onnx_model)
    graph = onnx_model.graph
    ...
    batch_dim_input = graph.input[0].type.tensor_type.shape.dim[0]
    assert batch_dim_input.dim_param == "batch_size" or batch_dim_input.dim_value == 0 or not batch_dim_input.HasField("dim_value")
```
```python
    state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    ...
    max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    assert max_diff < 1e-5, f"Numerical parity failure: max discrepancy {max_diff:.2e} >= 1e-5"
```
Assert `dim[1] == 24`, `dim[2] == 140` on input, `dim[1] == 3` on output, `classes == ["J", "Z", "Non-Dynamic"]`, and `< 1e-5` ORT parity across batches `1, 8, 32`.

---

### Frontend Assets, Types, Pure Feature Modules, Worker & Hooks

#### `frontend/public/models/dynamic_jz_classes.json` (config, file-I/O)

**Analog:** `frontend/public/models/alphabet_classes.json` (lines 1–27)

**JSON Array Format:**
```json
[
  "J",
  "Z",
  "Non-Dynamic"
]
```

---

#### `frontend/src/types/inference.ts` *(Modified)* (model, transform)

**Analog:** `frontend/src/types/inference.ts` (lines 1–46)

**Backward-Compatible Discriminated Union & Constants Pattern** (`frontend/src/types/inference.ts` lines 6–46):
```typescript
export interface ClassificationResult {
  predictedLabel: string | null;
  confidence: number;
  runnerUps: RunnerUpCandidate[];
  isIdle: boolean;
  latencyMs: number;
}

export type WorkerInMessage =
  | {
      type: 'INIT';
      modelUrl: string;
      classesUrl?: string;
      threshold?: number;
    }
  | {
      type: 'SET_THRESHOLD';
      threshold: number;
    }
  | {
      type: 'CLASSIFY';
      tensor: Float32Array;
    };
```
Keep existing fields unchanged and add optional extensions (`source?: 'static' | 'dynamic'` on `ClassificationResult`; optional `dynamicModelUrl?: string; dynamicClassesUrl?: string` on `INIT`; optional `handAnchors?: Float32Array` on `CLASSIFY`; `{ type: 'RESET_TRAJECTORY' }` union member), plus exported decoder types (`SpeedPresetId`, `DecoderSnapshot`, `SpeedPresetConfig`).

---

#### `frontend/src/features/normalization.ts` *(Modified)* (utility, transform)

**Analog:** `frontend/src/features/normalization.ts` (lines 1–66)

**Slot Selection & `Math.fround` Pattern** (`frontend/src/features/normalization.ts` lines 10–66):
```typescript
export function computePalmDistance(p0: LandmarkPoint, p9: LandmarkPoint): number {
  const dx9 = p9.x - p0.x;
  const dy9 = p9.y - p0.y;
  const dz9 = p9.z - p0.z;
  return Math.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9);
}
```
```typescript
  let bestLeft: HandDetection | null = null;
  let bestRight: HandDetection | null = null;

  for (const hand of hands) {
    if (!hand.landmarks || hand.landmarks.length !== POINTS_PER_HAND) continue;
    const score = hand.score ?? 1.0;
    if (hand.handedness === 'Left') {
      if (!bestLeft || score > (bestLeft.score ?? 0)) {
        bestLeft = hand;
      }
    } else if (hand.handedness === 'Right') {
      if (!bestRight || score > (bestRight.score ?? 0)) {
        bestRight = hand;
      }
    }
  }
```
Leave `normalizeFrame` 128-float math untouched; add `extractHandAnchors(hands: HandDetection[]): Float32Array` reusing the exact same `bestLeft`/`bestRight` selection and `computePalmDistance(p0, p9)` with `Math.fround(...)` into an 8-float `Float32Array`.

---

#### `frontend/src/features/trajectory.ts` (utility, transform)

**Analog:** `frontend/src/features/normalization.ts` (lines 1–35)

**Float32Array Precision & Constants Pattern:**
```typescript
import {
  FEATURE_VECTOR_SIZE,
} from '../types/landmarks';
```
Use `Math.fround(...)` on intermediate floats where matching Python `np.float32`, pre-allocate fixed `Float32Array` buffers inside `TrajectoryRingBuffer` (`T = 24`, `F = 140`, `ANCHORS_DIM = 8`), and export pure `buildTrajectoryTensor(frames128, anchors8)` mirroring `src/asl/features/trajectory.py` line-for-line so Python/TS parity stays `< 1e-5`.

---

#### `frontend/src/features/sequenceDecoder.ts` (service, event-driven)

**Analog:** `frontend/src/hooks/useAlphabetClassifier.ts` (lines 35–201 for pure TS decoupled controller class) and `frontend/src/workers/inference.worker.ts` (lines 57–91 for deterministic threshold evaluation)

**Decoupled State Machine Class Pattern** (`frontend/src/hooks/useAlphabetClassifier.ts` lines 35–49, 133–201):
```typescript
export class AlphabetClassifierController {
  ...
  private currentResult: ClassificationResult = { ...INITIAL_IDLE_RESULT };

  constructor(options = {}, ...) { ... }
  public processFrame(tensor: Float32Array): boolean { ... }
  public reset() { ... }
```
Write `SequenceDecoder` as a pure TypeScript class with zero React/DOM imports (`process(result: ClassificationResult, handAnchors: Float32Array | undefined, nowMs: number): DecoderSnapshot`, `setPreset(id)`, `setPaused(paused)`, `reset()`), using `nowMs` argument injection (defaulting to `performance.now()` in the React hook) so Vitest tests run deterministically in `< 10ms` without timer hacks.

---

#### `frontend/src/features/bufferControls.ts` (utility, event-driven)

**Analog:** `frontend/src/hooks/useAlphabetClassifier.ts` (lines 35–201 for pure TS logic decoupled from React DOM)

Export pure TypeScript buffer mutators (`insertSpace`, `backspaceChar`, `applyBufferText`) and `resolveBufferShortcut(eventLike, context)` (handling `Space`, `Backspace`, `Escape`, `KeyP` with active-element guard for `INPUT`/`TEXTAREA`/`SELECT`/`BUTTON`/`contenteditable`). See `## No Analog Found` for global keyboard shortcut listener notes.

---

#### `frontend/src/features/audioCue.ts` (utility, event-driven)

**Analog:** None in codebase — see `## No Analog Found` and `03-RESEARCH.md` Code Example 3 (lines 558–607).

---

#### `frontend/src/workers/inference.worker.ts` *(Modified)* (service, event-driven / transform)

**Analog:** `frontend/src/workers/inference.worker.ts` (lines 1–234)

**WASM Config, Validation, State Helpers & Error Envelope Pattern** (`frontend/src/workers/inference.worker.ts` lines 9–16, 46–48, 93–186):
```typescript
ort.env.wasm.wasmPaths = '/wasm/';
ort.env.wasm.numThreads = 1; // Single-thread WASM SIMD avoids SharedArrayBuffer COOP/COEP headers (DEP-01)
```
```typescript
export function getWorkerState() {
  return {
    hasSession: session !== null,
    classes: [...classes],
    currentThreshold,
  };
}

export function resetWorkerState() {
  session = null;
  classes = [];
  currentThreshold = DEFAULT_SENSITIVITY_THRESHOLD;
}
```
```typescript
    // Threat model T-02-04 mitigation:
    // Validate tensor type (Float32Array) and length (128)
    if (!(tensor instanceof Float32Array) || tensor.length !== 128) {
      postMsg({
        type: 'ERROR',
        error: `Invalid tensor input: expected Float32Array of length 128, got ...`,
      });
      return;
    }
```
Preserve all existing exports (`softmax`, `isZeroPresence`, `rankCandidates`, `getWorkerState`, `resetWorkerState`, `setSessionForTesting`, `handleWorkerMessage`) and Phase 2 default `INIT` behavior when `dynamicModelUrl` is omitted; add optional `dynamicSession` + `dynamicClasses` + `TrajectoryRingBuffer`, handle `RESET_TRAJECTORY`, validate optional `data.handAnchors` (`instanceof Float32Array && length === 8` with finite floats), flush trajectory ring buffer on zero-presence, gap `> 400ms`, or dynamic `'J'`/`'Z'` gate override (`>= Math.max(currentThreshold, 0.80)`).

---

#### `frontend/src/hooks/useAlphabetClassifier.ts` *(Modified)* (hook, streaming / event-driven)

**Analog:** `frontend/src/hooks/useAlphabetClassifier.ts` (lines 1–265)

**Controller & React Hook Lifecycle + Standby Reset Pattern** (`frontend/src/hooks/useAlphabetClassifier.ts` lines 22–28, 133–174, 231–258):
```typescript
export const INITIAL_IDLE_RESULT: ClassificationResult = {
  predictedLabel: null,
  confidence: 0,
  runnerUps: [],
  isIdle: true,
  latencyMs: 0,
};
```
```typescript
  useEffect(() => {
    if (!enabled) return;
    ...
    return () => {
      controller.terminate();
      controllerRef.current = null;
    };
  }, [enabled, modelUrl, classesUrl]);
```
**Phase 3 Fix (`D-09`, `D-10`):** When `enabled` becomes `false` (and in effect cleanup), explicitly call `setState({ isReady: false, error: null, result: { ...INITIAL_IDLE_RESULT } })` instead of returning early with stale state! Also accept optional `handAnchors?: Float32Array` in `processFrame(tensor, handAnchors)` and pass default `dynamicModelUrl = '/models/dynamic_jz.onnx'` + `dynamicClassesUrl = '/models/dynamic_jz_classes.json'` in `useAlphabetClassifier` options (keeping `AlphabetClassifierController` constructor defaults backward-compatible if omitted or passed cleanly without breaking Phase 2 `mockPostMessage` assertions!).

---

#### `frontend/src/hooks/useFingerspellingBuffer.ts` (hook, event-driven)

**Analog:** `frontend/src/hooks/useAlphabetClassifier.ts` (lines 219–264 for ref-backed controller hook) and `frontend/src/hooks/useWebcam.ts` (lines 185–211 for global event listener cleanup)

**Controller Ref + Global Listener Cleanup Pattern:**
```typescript
  const controllerRef = useRef<AlphabetClassifierController | null>(null);
  ...
  useEffect(() => {
    if (!enabled || !controllerRef.current) return;
    controllerRef.current.processFrame(normalizedTensor);
  }, [normalizedTensor, enabled]);
```
```typescript
    if (typeof navigator !== 'undefined' && navigator.mediaDevices?.addEventListener) {
      navigator.mediaDevices.addEventListener('devicechange', handleDeviceChange);
    }

    return () => {
      mounted = false;
      if (typeof navigator !== 'undefined' && navigator.mediaDevices?.removeEventListener) {
        navigator.mediaDevices.removeEventListener('devicechange', handleDeviceChange);
      }
      stopTracks();
    };
```
Hold `SequenceDecoder` and `CommitAudioCue` in `useRef`, drive `decoder.process(...)` on incoming `(alphabetResult, handAnchors, isCameraActive)`, reset decoder state cleanly on `!isCameraActive` while preserving `bufferText` (`D-09`), manage the `400ms` commit pulse `setTimeout` cleanup, and bind `window.addEventListener('keydown', ...)` guarded by `resolveBufferShortcut` with clean `removeEventListener` unmount cleanup.

---

### Frontend Components & Entry Points

#### `frontend/src/components/ErrorBoundary.tsx` (component, event-driven)

**Analog:** *None for React class ErrorBoundary mechanics* (see `## No Analog Found`); recovery card styling mirrors `frontend/src/components/LiveAlphabetCard.tsx` (lines 59–82) and `frontend/src/App.tsx` (lines 215–223).

**Dark-Slate Error Card & Primary CTA Pattern** (`LiveAlphabetCard.tsx` lines 61, 78–80; `App.tsx` lines 215–222):
```tsx
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-xl flex flex-col space-y-4 ${className}`}
      ...
    >
```
```tsx
          <div className="flex flex-col items-center text-rose-400 text-xs text-center px-4" data-testid="recognition-error">
            <AlertCircle className="w-6 h-6 mb-1 text-rose-500" />
            <span>{`Inference Error: ${error}`}</span>
          </div>
```
Use `bg-slate-950` full-screen backdrop, `bg-slate-900 border border-rose-600/80 rounded-xl p-6` recovery card (`4px` spacing scale), `text-xl font-semibold text-white` heading, `03-UI-SPEC.md` sanitized copy (`"Workspace Error Encountered: A rendering error interrupted the ASL interpreter. Select Reload Application to restore the interface."`), and `#4f46e5` (`bg-indigo-600 hover:bg-indigo-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500`) `"Reload Application"` button calling `window.location.reload()`.

---

#### `frontend/src/components/FingerspellingBuffer.tsx` (component, event-driven)

**Analog:** `frontend/src/components/LiveAlphabetCard.tsx` (lines 59–114 for card container & inset well) and `frontend/src/App.tsx` (lines 177–224 for wrapped action bar buttons)

**Card Container & Inset Stage Well Pattern** (`LiveAlphabetCard.tsx` lines 60–76):
```tsx
    <div
      className={`bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-xl flex flex-col space-y-4 ${className}`}
      data-testid="live-alphabet-card"
      role="region"
      aria-label="Real-time ASL Alphabet Recognition"
    >
      {/* Header with Title ... */}
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
        ...
      </div>
```
*(Update padding/gaps strictly to `03-UI-SPEC.md` 4px scale: `p-4`, `space-y-4`, `pb-3` -> `pb-3` is `12px`, valid 4px multiple!; replace `px-2.5 py-1` with `px-2 py-2` or `px-4 py-2`; `text-xs font-semibold` / `text-sm font-normal` / `text-xl font-semibold` only.)*
Implement:
- Header with title, `aria-live="polite"` character count (`tabular-nums`), `Pause` amber badge (`"Capture Paused — Live Recognition Active"`), and `"Edit Buffer Text"` / `"Finish Buffer Edit"` toggle.
- Bounded scrollable `bg-slate-950 rounded-lg border border-slate-800 p-4 min-h-28 max-h-40 overflow-y-auto` well rendering `20px` (`text-xl font-semibold font-mono`) characters strictly as JSX text nodes (`T-02-07` XSS mitigation), newly committed emerald pulse (`bg-emerald-950/80 text-emerald-300 ring-1 ring-emerald-500`), muted `slate-400 border-b-2 border-dashed border-slate-500` ghost char + `#4f46e5` caret, or inline `<textarea>` when editing.
- Wrapping `flex-wrap gap-2` action toolbar (`Insert Space`, `Backspace Character`, `Clear Buffer`, `Pause Capture` / `Resume Capture`) + inline destructive confirmation (`Confirm Clear` / `Keep Text`) without `window.confirm()`.

---

#### `frontend/src/components/DecoderControls.tsx` (component, event-driven)

**Analog:** `frontend/src/components/SensitivitySlider.tsx` (lines 25–64)

**Compact Right-Column Control Bar Pattern** (`SensitivitySlider.tsx` lines 25–37, 52–61):
```tsx
    <div
      className={`flex items-center justify-between space-x-3 bg-slate-900/90 border border-slate-800 rounded-lg px-3.5 py-2.5 ${className}`}
      data-testid="sensitivity-slider-container"
    >
```
Use `03-UI-SPEC.md` 4px-aligned padding (`px-4 py-2`, `flex-wrap gap-2`), 3-step segmented speed preset buttons (`Fast`, `Balanced`, `Deliberate`) with `#4f46e5` (`bg-indigo-600 text-white`) active pill, and silent-by-default sound toggle button (`VolumeX` / `Volume2` with exact `aria-label` & `title`: `"Enable Commit Sound"` / `"Mute Commit Sound"`).

---

#### `frontend/src/components/LiveAlphabetCard.tsx` *(Modified)* (component, event-driven)

**Analog:** `frontend/src/components/LiveAlphabetCard.tsx` (lines 1–159)

**Semantic Confidence Theme & Clamped Runner-Up Grid** (`LiveAlphabetCard.tsx` lines 24–46, 55–57, 77–156):
```tsx
  const getConfidenceTheme = (conf: number) => {
    if (conf >= 0.85) {
      return {
        bar: 'bg-emerald-500',
        text: 'text-emerald-400',
        badge: 'bg-emerald-950/80 border-emerald-800 text-emerald-400',
      };
    }
    if (conf >= 0.70) {
      return {
        bar: 'bg-cyan-500',
        text: 'text-cyan-400',
        badge: 'bg-cyan-950/80 border-cyan-800 text-cyan-400',
      };
    }
    return {
      bar: 'bg-amber-500',
      text: 'text-amber-400',
      badge: 'bg-amber-950/80 border-amber-800 text-amber-400',
    };
  };
```
**Phase 3 Fixes (`D-07`, `D-09`, `D-10`, `03-UI-SPEC.md`):**
1. **Standby guard first (`D-09`, `D-10`):** Check `isCameraActive === false` **before** `error` so stale worker errors/confidence/runner-ups never leak in Standby; zero `LatencyBadge` when inactive (`isIdle={isPureIdle || isCameraActive === false}`).
2. **Permanently mounted `8px` (`h-2`) dual progress bars (`D-07`, `D-10`):** Remove conditional `{!isPureIdle && ...}` wrapper (`lines 117–125`) so both the confidence track and the dwell-to-commit track (`#4f46e5` charging, `#10b981` instant `J`/`Z` commit, `role="progressbar"`) stay mounted at `h-2` with `w-0 opacity-0` when inactive (`0px` vertical shift).
3. **Typography, color & copy (`03-UI-SPEC.md`):** Replace `text-[11px]`/`text-3xl`/`text-6xl font-black` with strictly `text-xs font-semibold`, `text-sm font-normal`, `text-xl font-semibold`, and `text-5xl font-semibold` (Display 48px); replace `p-5`, `px-2.5 py-0.5`, `space-y-1.5`, `py-1.5`, `h-1.5` with `p-4`, `px-2 py-1`, `space-y-2`, `py-2`, `h-2`; remove `text-indigo-400` from decorative `Activity` icon; add `flex-wrap gap-2` to card header; adopt exact copy (`No Hand Detected`, `Resting / Transition`, `Uncertain Handshape`, `Camera Standby`, `Dynamic Stroke • Instant Commit`, `Repeat Guard: Release or slide slightly to repeat`, `Inference Engine Offline: ...`).

---

#### `frontend/src/components/CameraFeed.tsx` *(Modified)* (component, streaming)

**Analog:** `frontend/src/components/CameraFeed.tsx` (lines 1–52) and `frontend/src/App.tsx` (lines 215–222 for primary CTA)

**Container & Children Overlay Pattern** (`CameraFeed.tsx` lines 26–51):
```tsx
    <div
      className={`camera-feed-container relative overflow-hidden rounded-xl bg-slate-900 shadow-2xl border border-slate-800 flex items-center justify-center ${className}`}
      data-testid="camera-feed-container"
    >
      <video ... />
      {children}
    </div>
```
When `stream === null` (camera standby/idle and optional `onStartCamera` provided), render a darkened `bg-slate-950/80` Standby overlay inside `CameraFeed` displaying `"Camera Standby"`, `"Start camera feed to resume live hand tracking and fingerspelling. Accumulated buffer text is preserved."`, and `#4f46e5` (`bg-indigo-600 hover:bg-indigo-500`) `"Start Camera Feed"` primary CTA (`03-UI-SPEC.md:37, 135-136`).

---

#### `frontend/src/components/LatencyBadge.tsx` *(Modified)* (component, transform)

**Analog:** `frontend/src/components/LatencyBadge.tsx` (lines 1–29)

**Telemetry Pill Pattern** (`LatencyBadge.tsx` lines 15–28):
```tsx
  const displayLatency = isIdle ? '0.0' : latencyMs.toFixed(1);

  return (
    <div
      className={`inline-flex items-center space-x-1.5 px-2.5 py-1 rounded-full bg-slate-950 border border-slate-800 text-[11px] font-mono text-slate-300 ${className}`}
      data-testid="latency-badge"
      title="Client-side CPU WebAssembly execution latency"
    >
      <Cpu className="w-3 h-3 text-indigo-400 flex-shrink-0" />
      <span>{`${displayLatency}ms`}</span>
      <span className="text-slate-600">•</span>
      <span className="text-slate-400">CPU WASM</span>
    </div>
  );
```
Update per `03-UI-SPEC.md:39, 81`: remove `text-[11px]` -> `text-xs font-semibold tabular-nums whitespace-nowrap`, remove `.5` spacing (`px-2.5` -> `px-3` or `px-2`, `space-x-1.5` -> `gap-1`), remove `text-indigo-400` on decorative `Cpu` icon (`text-slate-400`), add `fps?: number` prop, and format readout `"Inference: {displayLatency}ms • {displayFps} FPS • CPU WASM"`.

---

#### `frontend/src/components/SensitivitySlider.tsx` *(Modified)* (component, event-driven)

**Analog:** `frontend/src/components/SensitivitySlider.tsx` (lines 1–65)

**Slider & Reset Button Pattern** (`SensitivitySlider.tsx` lines 25–64):
```tsx
      <div className="flex items-center space-x-2.5 flex-1 max-w-xs">
        <input
          id="sensitivity-slider-input"
          type="range"
          min={MIN_SENSITIVITY_THRESHOLD}
          max={MAX_SENSITIVITY_THRESHOLD}
          step={THRESHOLD_STEP}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          disabled={disabled}
          aria-label="Recognition sensitivity threshold slider"
          className="w-full accent-indigo-500 bg-slate-800 h-1.5 rounded-lg cursor-pointer disabled:opacity-50"
        />
        <button
          type="button"
          onClick={() => onChange(DEFAULT_SENSITIVITY_THRESHOLD)}
          disabled={disabled || Math.abs(value - DEFAULT_SENSITIVITY_THRESHOLD) < 1e-4}
          title="Reset sensitivity threshold to 70%"
          aria-label="Reset sensitivity threshold to default"
```
Update per `03-UI-SPEC.md:41, 63, 96, 122`: replace `px-3.5 py-2.5`, `space-x-3`, `space-x-2.5`, `h-1.5`, `w-3.5 h-3.5` with `4px`-scale classes (`px-4 py-2`, `gap-4`, `gap-2`, `h-2`, `w-4 h-4`, `flex-wrap`), remove `text-indigo-400` on decorative `Sliders` icon, render `#4f46e5` filled active track (`linear-gradient` based on percentage across `[0.50, 0.90]`), add `focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500`, and align reset `aria-label`/`title` to `"Reset Sensitivity Threshold"`.

---

#### `frontend/src/components/StatusAlerts.tsx` *(Modified)* (component, event-driven)

**Analog:** `frontend/src/components/StatusAlerts.tsx` (lines 1–87)

**Non-Blocking Polite Alert Overlay Pattern** (`StatusAlerts.tsx` lines 20–73):
```tsx
      {/* Permission Denied (NotAllowedError) */}
      {status === 'error' && errorType === 'NotAllowedError' && (
        <div
          className="flex items-center space-x-2.5 px-4 py-2 rounded-xl bg-rose-950/90 text-rose-200 border border-rose-700/80 shadow-xl backdrop-blur text-xs pointer-events-auto max-w-md text-center"
          data-testid="alert-permission-denied"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 flex-shrink-0" />
          <span>Camera permission denied. Please enable camera access in browser settings.</span>
        </div>
      )}
```
Add `landmarkerError?: string | null` prop so `useHandLandmarker().error` (`D-10`) renders `"Hand Tracker Offline: MediaPipe landmark model failed to load. Verify local /models/hand_landmarker.task asset and reload page."` (`data-testid="alert-landmarker-error"`), align existing error copy to `03-UI-SPEC.md:147-149`, and replace fractional spacing (`px-3.5 py-1.5`, `space-x-2.5`) with `px-4 py-2`, `gap-2` (`break-words`).

---

#### `frontend/src/components/DeviceSelector.tsx` *(Modified)* (component, event-driven)

**Analog:** `frontend/src/components/DeviceSelector.tsx` (lines 1–63)

**XSS-Safe Select Control Pattern** (`DeviceSelector.tsx` lines 27–58):
```tsx
      <select
        id="camera-select"
        value={selectedDeviceId || (devices[0]?.deviceId ?? '')}
        onChange={handleChange}
        disabled={disabled || devices.length === 0}
        aria-label="Select camera device"
        data-testid="device-selector"
        className="bg-slate-800 text-slate-200 border border-slate-700 rounded-lg px-2.5 py-1 text-xs focus:outline-none focus:ring-2 focus:ring-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer max-w-xs truncate"
      >
        ...
            const displayLabel = device.label && device.label.trim().length > 0
              ? device.label
              : `Camera ${index + 1}`;

            return (
              <option key={device.deviceId || `device-${index}`} value={device.deviceId}>
                {displayLabel}
              </option>
            );
```
Preserve JSX text escaping (`T-01-04`), update `px-2.5` -> `px-2 py-2`, `space-x-1.5` -> `gap-1`, `focus-visible:ring-2 focus-visible:ring-indigo-500`, `max-w-full`, and label `"Select Video Device"` (`03-UI-SPEC.md:121`).

---

#### `frontend/src/App.tsx` *(Modified)* (component, event-driven)

**Analog:** `frontend/src/App.tsx` (lines 1–424)

**Hook Wiring & Two-Column Dashboard Pattern** (`App.tsx` lines 57–86, 120–178, 265–310):
```tsx
  // Client-side MediaPipe landmark perception hook (LND-01)
  const {
    isReady: isLandmarkerReady,
    isLoading: isLandmarkerLoading,
    detectionResult,
  } = useHandLandmarker(videoRef, {
    enabled: cameraStatus === 'active',
  });
```
```tsx
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="h-9 w-9 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-bold shadow-lg shadow-indigo-500/30">
            ASL
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white">ASL Interpreter</h1>
            <p className="text-xs text-slate-400">Phase 02: Static Alphabet Modeling & CPU Browser Inference</p>
          </div>
        </div>
```
```tsx
            <button
              type="button"
              onClick={toggleInspector}
              className="w-full px-5 py-3.5 bg-slate-850/80 hover:bg-slate-800/80 transition flex items-center justify-between text-left border-b border-slate-800"
              aria-expanded={isInspectorOpen}
            >
```
**Key Phase 3 Changes (`D-09`, `D-10`, `03-UI-SPEC.md`):**
1. Compute `handAnchors = useMemo(() => extractHandAnchors(handDetections), [handDetections])` and pass to `useAlphabetClassifier(normalizedTensor, { threshold, enabled: isStreaming, handAnchors })`.
2. Mount `useFingerspellingBuffer({ result: alphabetResult, handAnchors, isCameraActive: isStreaming, isClassifierReady })` and render `<FingerspellingBuffer ... />` + `<DecoderControls ... />` in `lg:col-span-5` directly between `<LiveAlphabetCard />` and `<SensitivitySlider />`.
3. Destructure `error: landmarkerError` from `useHandLandmarker` (`D-10`), render `"Hand Tracker Offline"` in the navbar badge when `landmarkerError` is non-null (instead of `"Loading Model..."`), and pass `landmarkerError={landmarkerError?.message ?? null}` to `<StatusAlerts />`.
4. Fix all `D-10` & `03-UI-SPEC.md` audit defects:
   - Replace `bg-slate-850/80` (line 290) -> `bg-slate-800/60`.
   - Strip `"Phase 02: ..."` and `"(LND-02)"` -> use `"Real-Time Fingerspelling & Dynamic Letter Recognition"` and `"Webcam Feed & Hand Landmarks"`.
   - Add `flex-wrap gap-2` to `<header>`, status pill cluster, left webcam toolbar, and right controls.
   - Remove `indigo` from top-left `ASL` emblem (`bg-slate-800 border border-slate-700 text-slate-100`), `Skeleton On` button (`bg-slate-800 border-cyan-600/60 text-cyan-300`), and decorative `Activity` icon; keep `Start Camera Feed` / `Stop Camera Feed` copy (`Start Camera Feed` / `Stop Camera Feed`); normalize `4px` spacing and 4-size/2-weight typography (`h1` `text-xl font-semibold`, remove `text-[10px]`/`text-[11px]` inside `NormalizationInspector`).
   - Do NOT add any `fetch(`, `WebSocket`, `toDataURL`, or `toBlob` calls in `App.tsx` (`privacy.test.ts` enforcement).

---

#### `frontend/src/main.tsx` *(Modified)* (config, request-response)

**Analog:** `frontend/src/main.tsx` (lines 1–13)

**Root Mount Pattern:**
```tsx
  ReactDOM.createRoot(rootElement).render(
    <React.StrictMode>
      <ErrorBoundary>
        <App />
      </ErrorBoundary>
    </React.StrictMode>
  );
```

---

### Frontend Tests

#### `frontend/src/features/__tests__/trajectory.test.ts` (test, transform)

**Analog:** `frontend/src/features/__tests__/normalization.test.ts` (lines 1–178)

**Golden Fixture Parity & Tolerance Assertion Pattern** (`normalization.test.ts` lines 24–35, 158–178):
```typescript
const fixturePath = path.resolve(__dirname, '../../../../tests/fixtures/normalization_golden.json');
const rawData = fs.readFileSync(fixturePath, 'utf-8');
const golden: GoldenFixture = JSON.parse(rawData);
```
```typescript
      for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        expect(Number.isFinite(tensor[i])).toBe(true);
        expect(Number.isNaN(tensor[i])).toBe(false);
      }

      for (let i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        const diff = Math.abs(tensor[i] - caseData.expected_output[i]);
        expect(diff).toBeLessThanOrEqual(golden.tolerance);
      }
```
Copy fixture loading against `../../../../tests/fixtures/trajectory_golden.json`, assert `< 1e-5` cross-language parity on `(24, 140)` tensors, verify `TrajectoryRingBuffer` circular push, left-padding (`activeCount < 24`), `flush()`, and `> 400ms` stale gap reset.

---

#### `frontend/src/features/__tests__/sequenceDecoder.test.ts` (test, event-driven)

**Analog:** `frontend/src/features/__tests__/alphabetClassifier.test.ts` (lines 19–317)

**Pure TS State Evaluation Pattern** (`alphabetClassifier.test.ts` lines 101–182):
Organize `describe` blocks with deterministic synthetic `ClassificationResult` + `Float32Array(8)` anchor inputs and explicit `nowMs` timestamps testing: `Fast (240ms)` / `Balanced (375ms)` / `Deliberate (625ms)` presets, rolling majority vote gating, zero auto-repeat on continuous hold, release-gap repeat unlock, post-cooldown lateral bounce (`>= 0.35 * d_palm`) repeat unlock, dynamic `'J'`/`'Z'` instant commit, `500ms` `'I'`/`'D'` suppression, pause gating, and Standby reset.

---

#### `frontend/src/features/__tests__/bufferControls.test.ts` (test, event-driven)

**Analog:** `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` (lines 12–300)

Test pure buffer state actions (`insertSpace`, `backspaceChar`, `clearConfirm` flow, `togglePause`, direct text edit) and `resolveBufferShortcut` across `Space`, `Backspace`, `Escape`, `P`, modifier combos (`Ctrl+P` ignored), and `activeTagName` focus guards (`INPUT`, `TEXTAREA`, `SELECT`, `BUTTON`, `isContentEditable`).

---

#### `frontend/src/__tests__/FingerspellingBuffer.test.tsx` (test, event-driven)

**Analog:** `frontend/src/__tests__/LiveAlphabetCard.test.tsx` (lines 1–236)

**SSR `renderToString` & XSS Escaping Pattern** (`LiveAlphabetCard.test.tsx` lines 1–39, 218–236):
```tsx
import { describe, it, expect } from 'vitest';
import { renderToString } from 'react-dom/server';
```
```tsx
    expect(html).not.toContain('<script>alert("xss")</script>');
    expect(html).toContain('&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;');
```
Assert empty state (`Buffer Ready for Spelling`), active text + muted ghost cursor preview (`D-07`), `400ms` commit pulse styling (`D-08`), `Capture Paused` badge, inline `Clear Buffer` confirmation (`Confirm Clear` / `Keep Text`), inline `<textarea>` edit mode, `DecoderControls` presets + sound toggle, `ErrorBoundary` fallback card (`Reload Application`), and XSS escaping on buffer/ghost strings.

---

#### `frontend/src/workers/__tests__/inference.worker.test.ts` *(Modified)* (test, event-driven)

**Analog:** `frontend/src/workers/__tests__/inference.worker.test.ts` (lines 1–190)

Preserve existing Phase 2 `INIT` tests (when `dynamicModelUrl` is omitted, `mockCreateSession` is still called once with `/models/alphabet_mlp.onnx`), and add tests covering: optional `dynamicModelUrl` loading, `RESET_TRAJECTORY`, `handAnchors` validation (`length === 8`, finite check), rolling trajectory buffering (`activeCount >= 10`), dynamic `'J'`/`'Z'` override (`source: 'dynamic'`) flushing the ring buffer, and `Non-Dynamic` falling back to static MLP (`source: 'static'`).

---

#### `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` *(Modified)* (test, event-driven)

**Analog:** `frontend/src/hooks/__tests__/useAlphabetClassifier.test.ts` (lines 1–300)

Preserve existing Phase 2 controller unit tests and add assertions for `handAnchors` forwarding, `resetTrajectory()` / Standby reset (`result: INITIAL_IDLE_RESULT`, `isReady: false`, `error: null`) when `enabled` becomes `false` (`D-09`, `D-10`).

---

#### `frontend/src/__tests__/LiveAlphabetCard.test.tsx` *(Modified)* (test, event-driven)

**Analog:** `frontend/src/__tests__/LiveAlphabetCard.test.tsx` (lines 1–236)

Update Phase 2 copy/token assertions that intentionally changed under `D-10` & `03-UI-SPEC.md` (`'UNCERTAIN'` -> `'Uncertain Handshape'`, `'IDLE'` -> `'No Hand Detected'`, `'Inference Error: ...'` -> `'Inference Engine Offline: ...'`, `'border-cyan-800'` -> `'border-cyan-700'`, `'border-amber-800'` -> `'border-amber-700'`) and add assertions for: permanently mounted `h-2` confidence & dwell tracks (present even in Idle/Standby), dynamic `J`/`Z` `'Dynamic Stroke • Instant Commit'` badge, `'Repeat Guard: Release or slide slightly to repeat'` badge, and `isCameraActive === false` Standby shielding stale errors/confidence.

---

#### `frontend/src/__tests__/SensitivityControls.test.tsx` *(Modified)* (test, event-driven)

**Analog:** `frontend/src/__tests__/SensitivityControls.test.tsx` (lines 1–104)

Update assertions for `03-UI-SPEC.md` changes: `'Reset Sensitivity Threshold'` button title/aria-label, filled track style (`#4f46e5`), and `LatencyBadge` format (`'Inference: 3.2ms • 0 FPS • CPU WASM'` / `'0.0ms • 0 FPS • CPU WASM'`, `tabular-nums`).

---

#### `frontend/src/__tests__/dashboardIntegration.test.tsx` *(Modified)* (test, event-driven)

**Analog:** `frontend/src/__tests__/dashboardIntegration.test.tsx` (lines 1–71)

Update Phase 2 heading assertion (`'Webcam Ingestion &amp; Skeleton'` -> `'Webcam Feed &amp; Hand Landmarks'`), verify DOM ordering (`LiveAlphabetCard -> FingerspellingBuffer -> DecoderControls -> SensitivitySlider -> NormalizationInspector`), verify `FingerspellingBuffer` + `DecoderControls` mount in `lg:col-span-5`, verify `bg-slate-850` is absent (`bg-slate-800/60` present), and verify zero `"Phase 02:"` / `"LND-02"` strings appear.

---

#### `frontend/src/__tests__/privacy.test.ts` *(Modified)* (test, file-I/O)

**Analog:** `frontend/src/__tests__/privacy.test.ts` (lines 52–87)

**Static Source Egress Audit Pattern:**
```typescript
    const filesToAudit = [
      path.join(srcDir, 'hooks/useWebcam.ts'),
      path.join(srcDir, 'components/CameraFeed.tsx'),
      path.join(srcDir, 'components/DeviceSelector.tsx'),
      path.join(srcDir, 'components/StatusAlerts.tsx'),
      path.join(srcDir, 'features/normalization.ts'),
      path.join(srcDir, 'App.tsx'),
    ];
```
Extend `filesToAudit` with all new non-worker Phase 3 files (`features/trajectory.ts`, `features/sequenceDecoder.ts`, `features/bufferControls.ts`, `features/audioCue.ts`, `hooks/useFingerspellingBuffer.ts`, `components/FingerspellingBuffer.tsx`, `components/DecoderControls.tsx`, `components/ErrorBoundary.tsx`) so network/serialization patterns stay strictly forbidden outside `inference.worker.ts`.

---

## Shared Patterns

### 1. Locked 128-Float Feature & Cross-Language Parity (`< 1e-5`)
**Sources:** `src/asl/features/normalization.py` (lines 44–117), `frontend/src/features/normalization.ts` (lines 10–66), `tests/fixtures/normalization_golden.json`
**Apply to:** `src/asl/features/trajectory.py`, `frontend/src/features/normalization.ts`, `frontend/src/features/trajectory.ts`, `tests/fixtures/trajectory_golden.json`, `tests/test_trajectory_parity.py`, `frontend/src/features/__tests__/trajectory.test.ts`
- Keep indices `0..127` (`Slot 0 = Left`, `Slot 1 = Right`, flags at `63` and `127`) 100% unchanged; append 12 palm-scaled global wrist motion features at `128..139`.
- Use `bestLeft` / `bestRight` highest-score selection and `d_palm = ||P9 - P0||` (`max(d_palm, 1e-4)` guard against zero-palm division) identically in Python (`np.float32`) and TypeScript (`Math.fround`), verified against a shared golden JSON fixture within `1e-5`.

### 2. Pure TypeScript State Controllers Decoupled from React DOM
**Sources:** `frontend/src/hooks/useAlphabetClassifier.ts` (lines 35–201), `frontend/vite.config.ts` (lines 62–65)
**Apply to:** `frontend/src/features/sequenceDecoder.ts`, `frontend/src/features/bufferControls.ts`, `frontend/src/features/trajectory.ts`, `frontend/src/hooks/useFingerspellingBuffer.ts`
- Because `vite.config.ts` sets `test.environment: 'node'` with no `jsdom`/`@testing-library/react`, keep all state machines, timing/majority-vote logic, repeat guards, and keyboard shortcut resolution in pure TypeScript modules with injected timestamps (`nowMs`) and mockable state snapshots, wrapped thinly in React hooks (`useRef` + `useEffect`).

### 3. Safe Serialization, Input Validation & Zero-Egress Privacy
**Sources:** `scripts/export_onnx.py` (line 82), `scripts/train_alphabet.py` (line 31), `frontend/src/workers/inference.worker.ts` (lines 160–170), `frontend/src/components/LiveAlphabetCard.tsx` (lines 102–108, 139–144), `frontend/src/__tests__/privacy.test.ts` (lines 52–87)
**Apply to:** All Python training/export scripts, `inference.worker.ts`, `FingerspellingBuffer.tsx`, `ErrorBoundary.tsx`
- Load PyTorch weights with `torch.load(..., weights_only=True)` and NumPy archives with `np.load(..., allow_pickle=False)`.
- Validate `Float32Array` lengths (`128` for `tensor`, `8` for `handAnchors`) and finiteness inside `inference.worker.ts`.
- Render all predicted labels, buffer text, and ghost characters strictly as JSX text nodes (never `dangerouslySetInnerHTML`), sanitize `ErrorBoundary` display text, and keep all `fetch('/models/...')` calls exclusively inside `inference.worker.ts`.

### 4. Backward-Compatible Worker Protocol & Camera-Stop Standby Reset (`D-09`)
**Sources:** `frontend/src/types/inference.ts`, `frontend/src/workers/inference.worker.ts`, `frontend/src/hooks/useAlphabetClassifier.ts`
**Apply to:** `inference.ts`, `inference.worker.ts`, `useAlphabetClassifier.ts`, `useFingerspellingBuffer.ts`, `LiveAlphabetCard.tsx`
- Keep Phase 2 `INIT` (`dynamicModelUrl?`, `dynamicClassesUrl?`) and `CLASSIFY` (`handAnchors?`) fields optional so existing Phase 2 worker/hook contracts never break.
- On camera OFF (`enabled === false` / `cameraStatus !== 'active'`), reset classifier state (`isReady: false, error: null, result: INITIAL_IDLE_RESULT`), clear the worker trajectory ring buffer (`RESET_TRAJECTORY`), and reset `SequenceDecoder` dwell/vote/cooldown state while preserving `bufferText`.

### 5. Approved Phase 3 UI Contract & Audit Remediation (`03-UI-SPEC.md`, `D-10`)
**Sources:** `03-UI-SPEC.md` (lines 47–176), `frontend/src/components/LiveAlphabetCard.tsx`, `frontend/src/App.tsx`
**Apply to:** All new and modified components (`ErrorBoundary`, `FingerspellingBuffer`, `DecoderControls`, `LiveAlphabetCard`, `CameraFeed`, `LatencyBadge`, `SensitivitySlider`, `StatusAlerts`, `DeviceSelector`, `App.tsx`)
- Enforce `4px` spacing multiples (eliminate `.5` spacing utilities and `p-5` / `px-3`); keep progress tracks at `h-2` (`8px`) and permanently mounted inside `LiveAlphabetCard` (`0px` layout shift).
- Enforce strictly 4 font sizes (`text-xs`, `text-sm`, `text-xl`, `text-5xl`) and 2 font weights (`font-normal`, `font-semibold`), eliminating `text-[10px]` / `text-[11px]`.
- Reserve `#4f46e5` (`indigo`) strictly for the 5 approved slots (`03-UI-SPEC.md:94-101`); replace `bg-slate-850/80` with `bg-slate-800/60`; add `flex-wrap gap-2` to headers and toolbars; strip internal phase/requirement tags (`"Phase 02:"`, `"LND-02"`); use `focus-visible:ring-2 focus-visible:ring-indigo-500` on every interactive control.

---

## No Analog Found

Files (or specific sub-mechanisms) with no existing codebase analog — planner should follow `03-RESEARCH.md` and `03-UI-SPEC.md` specifications directly:

| File | Role | Data Flow | Reason | Reference Spec |
|------|------|-----------|--------|----------------|
| `frontend/src/features/audioCue.ts` | utility | event-driven | No Web Audio API (`AudioContext` / `OscillatorNode` / `GainNode`) sound synthesis exists in the codebase yet. | `03-RESEARCH.md` Pattern 4 & Code Example 3 (lines 410–415, 558–607); `03-UI-SPEC.md:202` |
| `frontend/src/components/ErrorBoundary.tsx` | component | event-driven | All existing React components are functional `React.FC`; no class-based `ErrorBoundary` (`getDerivedStateFromError` / `componentDidCatch`) exists yet (card/CTA styling still follows `LiveAlphabetCard.tsx` & `03-UI-SPEC.md`). | `03-UI-SPEC.md:132, 150, 245`; React `Component` lifecycle |
| `frontend/src/features/bufferControls.ts` *(keyboard guard portion)* | utility | event-driven | No global `window` `keydown` shortcut resolver with `document.activeElement` (`INPUT`/`TEXTAREA`/`SELECT`/`BUTTON`/`contenteditable`) focus guard exists yet. | `03-RESEARCH.md` Pattern 4 (lines 398–409); `03-UI-SPEC.md:211-216` |

---

## Metadata

**Analog search scope:** `src/asl/`, `scripts/`, `tests/`, `frontend/src/`, `frontend/public/models/` (all verified via `git ls-files`)
**Files scanned:** 36 existing git-tracked files read directly + `03-CONTEXT.md`, `03-RESEARCH.md`, `03-UI-SPEC.md`, `02-PATTERNS.md`
**Pattern extraction date:** 2026-11-25
