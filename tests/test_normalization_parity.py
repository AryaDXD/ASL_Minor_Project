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
def golden_data():
    with open(FIXTURES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def cases(golden_data):
    return {c["name"]: c for c in golden_data["cases"]}


def test_canonical_right_hand(cases, golden_data):
    tolerance = golden_data.get("tolerance", 1e-5)
    case = cases["canonical_right_hand"]
    tensor = normalize_frame(case["input"])

    # Shape and type contracts
    assert isinstance(tensor, np.ndarray)
    assert tensor.shape == (FEATURE_VECTOR_SIZE,)
    assert tensor.dtype == np.float32

    # Slot 0 (Left hand) must be completely zeroed
    assert np.all(tensor[:FLOATS_PER_HAND] == 0.0)

    # Slot 1 (Right hand) presence flag must be 1.0
    assert tensor[127] == 1.0

    # Wrist at origin
    assert tensor[64] == 0.0
    assert tensor[65] == 0.0
    assert tensor[66] == 0.0

    # Palm MCP (P9) normalized distance should be 1.0
    p9_dist = np.sqrt(tensor[91] ** 2 + tensor[92] ** 2 + tensor[93] ** 2)
    assert np.isclose(p9_dist, 1.0, atol=1e-5)

    # Numerical parity against golden expected output
    expected = np.array(case["expected_output"], dtype=np.float32)
    max_diff = float(np.max(np.abs(tensor - expected)))
    assert max_diff <= tolerance, f"Max difference {max_diff} exceeds tolerance {tolerance}"


def test_single_left_hand(cases):
    case = cases["single_left_hand"]
    tensor = normalize_frame(case["input"])

    # Slot 0 (Left hand) presence flag at index 63 must be 1.0
    assert tensor[63] == 1.0
    # Left hand wrist at origin
    assert tensor[0] == 0.0
    assert tensor[1] == 0.0
    assert tensor[2] == 0.0

    # Slot 1 (Right hand) must be completely zeroed
    assert np.all(tensor[FLOATS_PER_HAND:] == 0.0)
    assert tensor[127] == 0.0


def test_two_hands(cases):
    case = cases["two_hands"]
    tensor = normalize_frame(case["input"])

    # Both presence flags must be 1.0
    assert tensor[63] == 1.0
    assert tensor[127] == 1.0

    # Both wrists at origin
    assert tensor[0] == 0.0 and tensor[1] == 0.0 and tensor[2] == 0.0
    assert tensor[64] == 0.0 and tensor[65] == 0.0 and tensor[66] == 0.0


def test_zero_hands(cases):
    case = cases["zero_hands"]
    tensor = normalize_frame(case["input"])

    # All 128 elements must be exactly 0.0
    assert np.all(tensor == 0.0)
    assert tensor[63] == 0.0
    assert tensor[127] == 0.0


def test_clenched_fist_rigid_palm(cases):
    case = cases["clenched_fist"]
    tensor = normalize_frame(case["input"])

    # Palm MCP distance remains rigidly scaled to 1.0
    p9_dist = np.sqrt(tensor[91] ** 2 + tensor[92] ** 2 + tensor[93] ** 2)
    assert np.isclose(p9_dist, 1.0, atol=1e-5)


def test_scale_invariance(cases):
    distant_tensor = normalize_frame(cases["scale_extreme_distant"]["input"])
    near_tensor = normalize_frame(cases["scale_extreme_near"]["input"])

    # Normalized coordinates should be identical across distances within float rounding
    diff = np.max(np.abs(distant_tensor - near_tensor))
    assert diff <= 1e-4, f"Scale invariance violated: max diff {diff}"


def test_degenerate_zero_palm(cases):
    case = cases["degenerate_zero_palm"]
    tensor = normalize_frame(case["input"])

    # Must be finite (no NaN, no Inf per T-01-01 and T-01-02)
    assert np.all(np.isfinite(tensor))
    # Presence flag should still be set
    assert tensor[127] == 1.0


def test_duplicate_handedness_selection(cases):
    case = cases["duplicate_handedness_best_selection"]
    tensor = normalize_frame(case["input"])
    canonical_tensor = normalize_frame(cases["canonical_right_hand"]["input"])

    # Must match the higher confidence detection (canonical_right_hand), not clenched_fist
    assert np.array_equal(tensor, canonical_tensor)


def test_all_golden_cases_parity(golden_data):
    tolerance = golden_data.get("tolerance", 1e-5)
    for case in golden_data["cases"]:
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


def test_none_landmarks_and_non_finite_coordinates_sanitized(cases):
    """Verify {"landmarks": None} is skipped and NaN/Inf coordinates sanitize to 0.0."""
    # None landmarks should not raise TypeError
    assert np.all(normalize_frame([{"handedness": "Right", "landmarks": None}]) == 0.0)

    canonical = cases["canonical_right_hand"]["input"][0]
    bad_landmarks = [dict(pt) for pt in canonical["landmarks"]]
    bad_landmarks[1] = {"x": float("nan"), "y": float("inf"), "z": float("-inf")}
    tensor = normalize_frame([{"handedness": "Right", "score": 0.99, "landmarks": bad_landmarks}])
    assert np.all(np.isfinite(tensor))
    assert tensor[64 + 3] == 0.0
    assert tensor[64 + 4] == 0.0
    assert tensor[64 + 5] == 0.0
    assert tensor[127] == 1.0
