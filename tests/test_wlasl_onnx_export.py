"""Tests for WlaslBiGRU training, OOD calibration, ONNX Opset 17 export, and CPU ORT parity."""

import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from asl.models import (
    WLASL_INPUT_DIM,
    WLASL_NUM_CLASSES,
    WLASL_SEQUENCE_LENGTH,
    WlaslBiGRU,
)
from scripts.export.export_wlasl_onnx import export_wlasl_to_onnx
from scripts.data.prepare_wlasl_data import WLASL100_DEFAULT_GLOSSES, generate_synthetic_wlasl_dataset
from scripts.train.train_wlasl import load_wlasl_partition, train_wlasl_model

ONNX_MODEL_PATH = Path("frontend/public/models/wlasl100_classifier.onnx")
CLASSES_JSON_PATH = Path("frontend/public/models/wlasl100_classes.json")


def test_train_wlasl_model_and_export_onnx_roundtrip(tmp_path: Path):
    features_dir = tmp_path / "features"
    models_dir = tmp_path / "models"
    onnx_path = tmp_path / "wlasl100_classifier.onnx"
    classes_path = tmp_path / "wlasl100_classes.json"

    generate_synthetic_wlasl_dataset(
        output_dir=features_dir,
        num_signers=6,
        clips_per_class_per_signer=1,
        ood_clips=16,
        seed=42,
    )

    metrics = train_wlasl_model(
        features_dir=features_dir,
        models_dir=models_dir,
        epochs=6,
        batch_size=32,
        patience=4,
        seed=42,
    )
    assert metrics["num_classes"] == WLASL_NUM_CLASSES
    assert (models_dir / "wlasl100_classifier.pth").exists()
    assert (models_dir / "wlasl100_metrics.json").exists()
    assert 0.0 <= metrics["ood_calibration"]["msp_threshold"] <= 1.0
    assert 0.0 <= metrics["ood_calibration"]["entropy_threshold"] <= 1.0

    worst_diff = export_wlasl_to_onnx(
        checkpoint_path=models_dir / "wlasl100_classifier.pth",
        onnx_output_path=onnx_path,
        classes_json_path=classes_path,
        metrics_path=models_dir / "wlasl100_metrics.json",
    )
    assert worst_diff < 1e-5
    assert onnx_path.exists()
    assert classes_path.exists()
    loaded_classes = json.loads(classes_path.read_text(encoding="utf-8"))
    assert len(loaded_classes) == WLASL_NUM_CLASSES
    assert loaded_classes == list(WLASL100_DEFAULT_GLOSSES)


def test_load_wlasl_partition_rejects_bad_shape_and_nan(tmp_path: Path):
    bad_shape = tmp_path / "bad_shape.npz"
    np.savez_compressed(
        bad_shape,
        features=np.zeros((2, 16, 140), dtype=np.float32),
        labels=np.zeros(2, dtype=np.int64),
        classes=np.array(WLASL100_DEFAULT_GLOSSES),
    )
    with pytest.raises(ValueError):
        load_wlasl_partition(bad_shape)

    nan_file = tmp_path / "nan.npz"
    bad_x = np.zeros((2, 32, 140), dtype=np.float32)
    bad_x[0, 5, 10] = np.nan
    np.savez_compressed(
        nan_file,
        features=bad_x,
        labels=np.zeros(2, dtype=np.int64),
        classes=np.array(WLASL100_DEFAULT_GLOSSES),
    )
    with pytest.raises(ValueError):
        load_wlasl_partition(nan_file)


def test_committed_wlasl_onnx_and_classes_assets():
    if not ONNX_MODEL_PATH.exists() or not CLASSES_JSON_PATH.exists():
        pytest.skip("WLASL100 ONNX assets not exported yet")

    classes = json.loads(CLASSES_JSON_PATH.read_text(encoding="utf-8"))
    assert len(classes) == WLASL_NUM_CLASSES
    assert len(set(classes)) == WLASL_NUM_CLASSES
    assert all(isinstance(c, str) and bool(c.strip()) for c in classes)

    onnx_model = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(onnx_model)

    opsets = [op.version for op in onnx_model.opset_import if op.domain in ("", "ai.onnx")]
    assert 17 in opsets, f"Expected ONNX Opset 17, got {opsets}"

    graph = onnx_model.graph
    assert len(graph.input) == 1 and graph.input[0].name == "input"
    assert len(graph.output) == 1 and graph.output[0].name == "output"

    in_dims = graph.input[0].type.tensor_type.shape.dim
    assert len(in_dims) == 3
    assert in_dims[1].dim_value == WLASL_SEQUENCE_LENGTH == 32
    assert in_dims[2].dim_value == WLASL_INPUT_DIM == 140

    out_dims = graph.output[0].type.tensor_type.shape.dim
    assert len(out_dims) == 2
    assert out_dims[1].dim_value == WLASL_NUM_CLASSES == 100

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    rng = np.random.RandomState(2026)
    for batch_size in (1, 4, 8):
        x = rng.uniform(-1.0, 1.0, size=(batch_size, 32, 140)).astype(np.float32)
        out = session.run(None, {"input": x})[0]
        assert out.shape == (batch_size, 100)
        assert np.all(np.isfinite(out))

    ckpt_path = Path("data/models/wlasl100_classifier.pth")
    if ckpt_path.exists():
        model = WlaslBiGRU()
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()
        for batch_size in (1, 4, 8):
            x = rng.uniform(-1.0, 1.0, size=(batch_size, 32, 140)).astype(np.float32)
            with torch.no_grad():
                pt_out = model(torch.from_numpy(x)).numpy()
            ort_out = session.run(None, {"input": x})[0]
            assert float(np.max(np.abs(pt_out - ort_out))) < 1e-5
