import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from asl.models.dynamic_jz import (
    DYNAMIC_CLASSES,
    DYNAMIC_INPUT_DIM,
    DYNAMIC_NUM_CLASSES,
    DYNAMIC_SEQUENCE_LENGTH,
    DynamicJZGRU,
)
from scripts.export_dynamic_onnx import (
    export_dynamic_and_verify,
    generate_dynamic_test_sequences,
)

ONNX_MODEL_PATH = Path("frontend/public/models/dynamic_jz.onnx")
CLASSES_JSON_PATH = Path("frontend/public/models/dynamic_jz_classes.json")
CHECKPOINT_PATH = Path("data/models/dynamic_jz.pth")


def test_dynamic_classes_json_specification():
    """Assert dynamic_jz_classes.json matches canonical ["J", "Z", "Non-Dynamic"]."""
    if not CLASSES_JSON_PATH.exists():
        pytest.skip("frontend/public/models/dynamic_jz_classes.json not generated yet")

    with open(CLASSES_JSON_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)

    assert classes == ["J", "Z", "Non-Dynamic"]
    assert classes == DYNAMIC_CLASSES


def test_dynamic_onnx_model_structural_integrity():
    """Assert Opset 17 ONNX model passes onnx.checker and exposes (batch, 24, 140) -> (batch, 3)."""
    if not ONNX_MODEL_PATH.exists():
        pytest.skip("frontend/public/models/dynamic_jz.onnx not exported yet")

    onnx_model = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(onnx_model)

    opsets = [op.version for op in onnx_model.opset_import if op.domain in ("", "ai.onnx")]
    assert 17 in opsets, f"Expected ONNX Opset 17, got opsets {opsets}"

    graph = onnx_model.graph
    assert len(graph.input) == 1
    assert graph.input[0].name == "input"
    assert len(graph.output) == 1
    assert graph.output[0].name == "output"

    in_dims = graph.input[0].type.tensor_type.shape.dim
    assert len(in_dims) == 3
    assert (
        in_dims[0].dim_param == "batch_size"
        or in_dims[0].dim_value == 0
        or not in_dims[0].HasField("dim_value")
    )
    assert in_dims[1].dim_value == DYNAMIC_SEQUENCE_LENGTH == 24
    assert in_dims[2].dim_value == DYNAMIC_INPUT_DIM == 140

    out_dims = graph.output[0].type.tensor_type.shape.dim
    assert len(out_dims) == 2
    assert (
        out_dims[0].dim_param == "batch_size"
        or out_dims[0].dim_value == 0
        or not out_dims[0].HasField("dim_value")
    )
    assert out_dims[1].dim_value == DYNAMIC_NUM_CLASSES == 3


def test_dynamic_onnx_numerical_parity_against_pytorch():
    """Verify < 1e-5 CPU ORT parity against PyTorch across batch sizes 1, 8, and 32."""
    if not ONNX_MODEL_PATH.exists() or not CHECKPOINT_PATH.exists():
        pytest.skip("Dynamic checkpoint or ONNX export not generated yet")

    model = DynamicJZGRU(input_dim=DYNAMIC_INPUT_DIM, num_classes=DYNAMIC_NUM_CLASSES)
    state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])

    for batch_size in (1, 8, 32):
        test_seqs = generate_dynamic_test_sequences(batch_size=batch_size, seed=1337)
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(test_seqs)).numpy()
        onnx_logits = session.run(None, {"input": test_seqs})[0]
        assert onnx_logits.shape == (batch_size, DYNAMIC_NUM_CLASSES)
        max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
        assert max_diff < 1e-5, (
            f"CPU ORT parity failure for batch={batch_size}: {max_diff:.2e} >= 1e-5"
        )


def test_export_dynamic_and_verify_roundtrip(tmp_path: Path):
    """Verify export_dynamic_and_verify exports valid Opset 17 ONNX with < 1e-5 parity."""
    torch.manual_seed(123)
    model = DynamicJZGRU()
    ckpt_path = tmp_path / "dynamic_jz.pth"
    onnx_path = tmp_path / "dynamic_jz.onnx"
    classes_path = tmp_path / "dynamic_jz_classes.json"
    torch.save(model.state_dict(), ckpt_path)

    max_diff = export_dynamic_and_verify(
        checkpoint_path=ckpt_path,
        onnx_output_path=onnx_path,
        classes_json_path=classes_path,
        metrics_path=None,
    )
    assert max_diff < 1e-5
    assert onnx_path.exists()
    assert classes_path.exists()
    assert json.loads(classes_path.read_text(encoding="utf-8")) == ["J", "Z", "Non-Dynamic"]
