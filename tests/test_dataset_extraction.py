import numpy as np
import pytest

from asl.features.normalization import (
    FEATURE_VECTOR_SIZE,
    FLOATS_PER_COORDINATE,
    FLOATS_PER_HAND,
    POINTS_PER_HAND,
)
from scripts.data.extract_landmarks import (
    TARGET_CLASSES,
    mirror_normalized_tensor,
)


def test_target_classes_specification():
    """Verify that the target class list matches Decision D-01: 24 static letters + 'nothing'."""
    assert len(TARGET_CLASSES) == 25
    assert "nothing" in TARGET_CLASSES
    assert "J" not in TARGET_CLASSES, "Motion letter J must be deferred to Phase 3"
    assert "Z" not in TARGET_CLASSES, "Motion letter Z must be deferred to Phase 3"
    assert "del" not in TARGET_CLASSES, "Non-alphabet token 'del' must be excluded"
    assert "space" not in TARGET_CLASSES, "Non-alphabet token 'space' must be excluded"

    # Verify all 24 static letters are present
    expected_letters = [chr(c) for c in range(ord("A"), ord("Z") + 1) if chr(c) not in ("J", "Z")]
    assert len(expected_letters) == 24
    for letter in expected_letters:
        assert letter in TARGET_CLASSES


def test_mirror_normalized_tensor_right_to_left():
    """Test mirroring a right-hand sample (Slot 1) into left-hand (Slot 0) per D-03."""
    tensor = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)

    # Populate Slot 1 (Right hand)
    for i in range(POINTS_PER_HAND):
        base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
        tensor[base] = 0.35 + i * 0.01      # x
        tensor[base + 1] = 0.55 + i * 0.01  # y
        tensor[base + 2] = -0.15 + i * 0.01 # z
    tensor[127] = 1.0  # Right hand presence flag

    mirrored = mirror_normalized_tensor(tensor)

    # Assert shape and dtype
    assert mirrored.shape == (FEATURE_VECTOR_SIZE,)
    assert mirrored.dtype == np.float32

    # Slot 1 must now be cleared
    assert mirrored[127] == 0.0
    assert np.all(mirrored[FLOATS_PER_HAND:] == 0.0)

    # Slot 0 must be populated with inverted x and preserved y, z
    assert mirrored[63] == 1.0
    for i in range(POINTS_PER_HAND):
        src_base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
        dst_base = i * FLOATS_PER_COORDINATE
        assert np.isclose(mirrored[dst_base], -tensor[src_base]), f"x at point {i} not inverted"
        assert np.isclose(mirrored[dst_base + 1], tensor[src_base + 1]), f"y at point {i} not preserved"
        assert np.isclose(mirrored[dst_base + 2], tensor[src_base + 2]), f"z at point {i} not preserved"


def test_mirror_normalized_tensor_left_to_right():
    """Test mirroring a left-hand sample (Slot 0) into right-hand (Slot 1) per D-03."""
    tensor = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)

    # Populate Slot 0 (Left hand)
    for i in range(POINTS_PER_HAND):
        base = i * FLOATS_PER_COORDINATE
        tensor[base] = -0.42 + i * 0.01
        tensor[base + 1] = 0.28 + i * 0.01
        tensor[base + 2] = 0.11 + i * 0.01
    tensor[63] = 1.0  # Left hand presence flag

    mirrored = mirror_normalized_tensor(tensor)

    # Slot 0 must now be cleared
    assert mirrored[63] == 0.0
    assert np.all(mirrored[:FLOATS_PER_HAND] == 0.0)

    # Slot 1 must be populated with inverted x and preserved y, z
    assert mirrored[127] == 1.0
    for i in range(POINTS_PER_HAND):
        src_base = i * FLOATS_PER_COORDINATE
        dst_base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
        assert np.isclose(mirrored[dst_base], -tensor[src_base])
        assert np.isclose(mirrored[dst_base + 1], tensor[src_base + 1])
        assert np.isclose(mirrored[dst_base + 2], tensor[src_base + 2])


def test_mirror_normalized_tensor_double_mirror_invariance():
    """Mirroring twice should return the exact original tensor (identity)."""
    tensor = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    for i in range(POINTS_PER_HAND):
        base = FLOATS_PER_HAND + i * FLOATS_PER_COORDINATE
        tensor[base] = 0.25 + i * 0.02
        tensor[base + 1] = 0.35 + i * 0.02
        tensor[base + 2] = -0.05 + i * 0.02
    tensor[127] = 1.0

    double_mirrored = mirror_normalized_tensor(mirror_normalized_tensor(tensor))
    np.testing.assert_allclose(double_mirrored, tensor, atol=1e-6)


def test_mirror_normalized_tensor_empty():
    """Mirroring an empty / idle tensor should return all zeros."""
    tensor = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    mirrored = mirror_normalized_tensor(tensor)
    assert mirrored.shape == (FEATURE_VECTOR_SIZE,)
    assert np.all(mirrored == 0.0)


def test_extract_features_from_image_idle_class(monkeypatch):
    """Verify that extract_features_from_image returns zeros for idle/nothing when no landmarks detected."""
    from scripts.data import extract_landmarks

    class MockDetector:
        def detect(self, mp_image):
            class MockResult:
                hand_landmarks = []
                handedness = []
            return MockResult()

    monkeypatch.setattr(extract_landmarks, "_worker_detector", MockDetector())
    # Mock mp.Image.create_from_file
    monkeypatch.setattr(extract_landmarks.mp.Image, "create_from_file", lambda p: None)

    # For idle class, empty detection must return zeros with shape (128,)
    tensor = extract_landmarks.extract_features_from_image("dummy_path.jpg", is_idle_class=True)
    assert tensor is not None
    assert tensor.shape == (FEATURE_VECTOR_SIZE,)
    assert np.all(tensor == 0.0)

    # For active class, empty detection must return None (discard sample)
    active_tensor = extract_landmarks.extract_features_from_image("dummy_path.jpg", is_idle_class=False)
    assert active_tensor is None
