from typing import Any, Dict, List, Optional
import numpy as np

POINTS_PER_HAND = 21
FLOATS_PER_COORDINATE = 3
FLOATS_PER_HAND = 64
FEATURE_VECTOR_SIZE = 128


def _get_coord(pt: Any, key: str) -> float:
    """Extract coordinate from dict or object attribute."""
    if isinstance(pt, dict):
        return float(pt[key])
    return float(getattr(pt, key))


def _get_handedness(hand: Any) -> Optional[str]:
    """Extract handedness string ('Left' or 'Right') from dict or object."""
    if isinstance(hand, dict):
        handedness = hand.get("handedness")
        if handedness is None and "category_name" in hand:
            handedness = hand["category_name"]
    else:
        handedness = getattr(hand, "handedness", None)
        if handedness is None:
            handedness = getattr(hand, "category_name", None)
    return str(handedness) if handedness is not None else None


def _get_score(hand: Any) -> float:
    """Extract detection score from dict or object."""
    if isinstance(hand, dict):
        return float(hand.get("score", 1.0))
    return float(getattr(hand, "score", 1.0))


def _get_landmarks(hand: Any) -> List[Any]:
    """Extract landmarks list from dict or object."""
    if isinstance(hand, dict):
        return hand.get("landmarks") or []
    return getattr(hand, "landmarks", None) or []


def _write_hand_slot(tensor: np.ndarray, offset: int, landmarks: List[Any]) -> None:
    """
    Normalizes a single hand's 21 landmarks into tensor at the given slot offset.
    Wrist (P0) is translated to origin (0,0,0).
    Coordinates are scaled by rigid anatomical palm distance d_palm = ||P9 - P0||.
    If d_palm <= 1e-6, scale defaults to 1.0 to prevent division by zero.
    Sets binary presence flag to 1.0 at offset + 63.
    """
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
    scale = 1.0 / d_palm if np.isfinite(d_palm) and d_palm > 1e-6 else 1.0

    for i in range(POINTS_PER_HAND):
        pt = landmarks[i]
        base = offset + i * FLOATS_PER_COORDINATE
        pt_x = _get_coord(pt, "x")
        pt_y = _get_coord(pt, "y")
        pt_z = _get_coord(pt, "z")

        vx = (pt_x - p0_x) * scale
        vy = (pt_y - p0_y) * scale
        vz = (pt_z - p0_z) * scale
        tensor[base] = np.float32(vx) if np.isfinite(vx) else np.float32(0.0)
        tensor[base + 1] = np.float32(vy) if np.isfinite(vy) else np.float32(0.0)
        tensor[base + 2] = np.float32(vz) if np.isfinite(vz) else np.float32(0.0)

    tensor[offset + 63] = np.float32(1.0)


def normalize_frame(hands: List[Any]) -> np.ndarray:
    """
    Normalizes up to two hands into a 128-float deterministic tensor.
    Slot 0 = Left hand (indices 0..63)
    Slot 1 = Right hand (indices 64..127)
    Each slot: 63 interleaved coordinates [x0, y0, z0, ..., x20, y20, z20] + 1 presence flag.
    Absent hand slots are filled with 0.0 with presence flag 0.0.
    """
    tensor = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)

    best_left: Optional[Any] = None
    best_right: Optional[Any] = None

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

    if best_left is not None:
        _write_hand_slot(tensor, 0, _get_landmarks(best_left))
    if best_right is not None:
        _write_hand_slot(tensor, FLOATS_PER_HAND, _get_landmarks(best_right))

    return tensor
