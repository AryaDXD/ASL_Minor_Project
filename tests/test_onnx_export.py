import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from asl.models.alphabet_mlp import INPUT_DIM, NUM_CLASSES, AlphabetMLP
from scripts.data.extract_landmarks import TARGET_CLASSES

ONNX_MODEL_PATH = Path("frontend/public/models/alphabet_mlp.onnx")
CLASSES_JSON_PATH = Path("frontend/public/models/alphabet_classes.json")
CHECKPOINT_PATH = Path("data/models/alphabet_mlp.pth")


def test_classes_json_specification():
    """Assert alphabet_classes.json contains 25 classes matching D-01."""
    if not CLASSES_JSON_PATH.exists():
        pytest.skip("frontend/public/models/alphabet_classes.json not generated yet")

    with open(CLASSES_JSON_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)

    assert len(classes) == 25
    assert "nothing" in classes
    assert "J" not in classes, "Motion letter J must be deferred to Phase 3"
    assert "Z" not in classes, "Motion letter Z must be deferred to Phase 3"
    assert classes == TARGET_CLASSES


def test_onnx_model_structural_integrity():
    """Assert ONNX model exists, passes onnx.checker, and has dynamic axes."""
    if not ONNX_MODEL_PATH.exists():
        pytest.skip("frontend/public/models/alphabet_mlp.onnx not exported yet")

    onnx_model = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(onnx_model)

    # Check input and output node specs
    graph = onnx_model.graph
    assert len(graph.input) == 1
    assert graph.input[0].name == "input"

    assert len(graph.output) == 1
    assert graph.output[0].name == "output"

    # Input dimension: 128
    input_dim = graph.input[0].type.tensor_type.shape.dim[1].dim_value
    assert input_dim == 128

    # Output dimension: 25 classes
    output_dim = graph.output[0].type.tensor_type.shape.dim[1].dim_value
    assert output_dim == 25

    # Batch dimension is dynamic (dim_param set rather than fixed int)
    batch_dim_input = graph.input[0].type.tensor_type.shape.dim[0]
    assert batch_dim_input.dim_param == "batch_size" or batch_dim_input.dim_value == 0 or not batch_dim_input.HasField("dim_value")

    batch_dim_output = graph.output[0].type.tensor_type.shape.dim[0]
    assert batch_dim_output.dim_param == "batch_size" or batch_dim_output.dim_value == 0 or not batch_dim_output.HasField("dim_value")


def test_onnx_numerical_parity_against_pytorch():
    """Verify maximum absolute difference between PyTorch and ONNX Runtime is < 1e-5."""
    if not ONNX_MODEL_PATH.exists() or not CHECKPOINT_PATH.exists():
        pytest.skip("Model checkpoint or ONNX export not generated yet")

    model = AlphabetMLP(input_dim=INPUT_DIM, num_classes=NUM_CLASSES)
    state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])

    rng = np.random.RandomState(1337)
    test_vectors = np.zeros((50, INPUT_DIM), dtype=np.float32)
    for i in range(50):
        if i % 3 == 0:
            test_vectors[i, 64:127] = rng.uniform(-0.5, 0.5, 63)
            test_vectors[i, 127] = 1.0
        elif i % 3 == 1:
            test_vectors[i, 0:63] = rng.uniform(-0.5, 0.5, 63)
            test_vectors[i, 63] = 1.0
        else:
            pass  # idle

    with torch.no_grad():
        torch_logits = model(torch.from_numpy(test_vectors)).numpy()

    onnx_logits = session.run(None, {"input": test_vectors})[0]

    max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    assert max_diff < 1e-5, f"Numerical parity failure: max discrepancy {max_diff:.2e} >= 1e-5"
