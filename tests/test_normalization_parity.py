import json
from pathlib import Path
import numpy as np
import pytest

from asl.features.normalization import (
    FEATURE_VECTOR_SIZE,
    FLOATS_PER_HAND,
    normalize_frame,
)

FIXTURES_PATH = Path(__file__).parent / "fixtures" / "normalization_golden.json"


@pytest.fixture
def golden_cases():
    with open(FIXTURES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def test_canonical_right_hand(golden_cases):
    tolerance = golden_cases.get("tolerance", 1e-5)
    cases = {c["name"]: c for c in golden_cases["cases"]}
    assert "canonical_right_hand" in cases, "Missing canonical_right_hand test case"

    case = cases["canonical_right_hand"]
    tensor = normalize_frame(case["input"])

    # Shape and type contracts
    assert isinstance(tensor, np.ndarray)
    assert tensor.shape == (FEATURE_VECTOR_SIZE,)
    assert tensor.dtype == np.float32

    # Slot 0 (Left hand) must be unpopulated
    assert np.all(tensor[:FLOATS_PER_HAND] == 0.0)

    # Slot 1 (Right hand) presence flag must be 1.0
    assert tensor[127] == 1.0

    # Wrist at origin
    assert tensor[64] == 0.0
    assert tensor[65] == 0.0
    assert tensor[66] == 0.0

    # Numerical parity against golden expected output
    expected = np.array(case["expected_output"], dtype=np.float32)
    max_diff = float(np.max(np.abs(tensor - expected)))
    assert max_diff <= tolerance, f"Max difference {max_diff} exceeds tolerance {tolerance}"


def test_all_golden_cases_parity(golden_cases):
    tolerance = golden_cases.get("tolerance", 1e-5)
    for case in golden_cases["cases"]:
        tensor = normalize_frame(case["input"])
        expected = np.array(case["expected_output"], dtype=np.float32)

        assert isinstance(tensor, np.ndarray)
        assert tensor.shape == (FEATURE_VECTOR_SIZE,)
        assert tensor.dtype == np.float32

        # Check for non-finite values (NaN / Inf) per T-01-02
        assert np.all(np.isfinite(tensor)), f"Non-finite values found in {case['name']}"

        max_diff = float(np.max(np.abs(tensor - expected)))
        assert (
            max_diff <= tolerance
        ), f"Case {case['name']} max difference {max_diff} exceeds tolerance {tolerance}"
