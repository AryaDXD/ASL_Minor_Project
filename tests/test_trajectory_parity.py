import inspect
import json
from pathlib import Path
import numpy as np
import pytest

from asl.features import (
    ANCHORS_DIM,
    MOTION_FEATURES_PER_FRAME,
    TRAJECTORY_FEATURE_DIM,
    TRAJECTORY_WINDOW_SIZE,
    build_trajectory_tensor,
    extract_hand_anchors,
    mirror_sequence,
    normalize_frame,
)
from scripts.data.extract_landmarks import mirror_normalized_tensor
from scripts.tools.record_dynamic_letters import (
    TARGET_DYNAMIC_LABELS,
    parse_args,
    record_dynamic_clips,
    save_landmark_clip,
    validate_clip_payload,
)

FIXTURES_PATH = Path(__file__).parent / "fixtures" / "trajectory_golden.json"


@pytest.fixture
def golden_data():
    with open(FIXTURES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def golden_cases(golden_data):
    return {c["name"]: c for c in golden_data["cases"]}


def test_trajectory_constants():
    assert TRAJECTORY_WINDOW_SIZE == 24
    assert MOTION_FEATURES_PER_FRAME == 12
    assert TRAJECTORY_FEATURE_DIM == 140
    assert ANCHORS_DIM == 8


def test_all_golden_cases_parity(golden_data):
    tolerance = golden_data.get("tolerance", 1e-5)
    assert tolerance == 1e-5

    for case in golden_data["cases"]:
        frames = case["frames"]
        assert len(frames) == TRAJECTORY_WINDOW_SIZE

        frames_128 = np.stack([normalize_frame(h) for h in frames], axis=0)
        anchors_8 = np.stack([extract_hand_anchors(h) for h in frames], axis=0)

        assert anchors_8.dtype == np.float32
        assert anchors_8.shape == (TRAJECTORY_WINDOW_SIZE, ANCHORS_DIM)
        expected_anchors = np.array(case["expected_anchors"], dtype=np.float32).reshape(
            TRAJECTORY_WINDOW_SIZE, ANCHORS_DIM
        )
        assert np.max(np.abs(anchors_8 - expected_anchors)) <= tolerance

        traj = build_trajectory_tensor(frames_128, anchors_8)
        assert isinstance(traj, np.ndarray)
        assert traj.dtype == np.float32
        assert traj.shape == (TRAJECTORY_WINDOW_SIZE, TRAJECTORY_FEATURE_DIM)
        assert np.all(np.isfinite(traj)), f"Non-finite values in {case['name']}"

        expected_traj_flat = np.array(case["expected_trajectory"], dtype=np.float32)
        assert expected_traj_flat.shape == (TRAJECTORY_WINDOW_SIZE * TRAJECTORY_FEATURE_DIM,)
        expected_traj = expected_traj_flat.reshape(TRAJECTORY_WINDOW_SIZE, TRAJECTORY_FEATURE_DIM)

        max_diff = float(np.max(np.abs(traj - expected_traj)))
        assert max_diff <= tolerance, f"{case['name']} diff {max_diff} > {tolerance}"
        assert np.array_equal(traj[:, :128], frames_128)


def test_two_hand_dropout_velocity_and_centering_invariants(golden_cases):
    case = golden_cases["two_hand_partial_dropout"]
    frames = case["frames"]
    frames_128 = np.stack([normalize_frame(h) for h in frames], axis=0)
    anchors_8 = np.stack([extract_hand_anchors(h) for h in frames], axis=0)
    traj = build_trajectory_tensor(frames_128, anchors_8)

    # Initial frame velocities must be zero
    assert np.all(traj[0, 128:131] == 0.0)
    assert np.all(traj[0, 134:137] == 0.0)

    # Absent Left frames (8..11) and empty frame (19) have zero Slot 0 motion
    for t in [8, 9, 10, 11, 19]:
        assert traj[t, 63] == 0.0
        assert np.all(traj[t, 128:134] == 0.0)

    # Returning Left frame (t=12) has zero velocity because t-1 was absent, non-zero centered pos
    assert traj[12, 63] == 1.0
    assert np.all(traj[12, 128:131] == 0.0)
    assert np.any(traj[12, 131:134] != 0.0)

    # Absent Right frames (16..18) and empty frame (19) have zero Slot 1 motion
    for t in [16, 17, 18, 19]:
        assert traj[t, 127] == 0.0
        assert np.all(traj[t, 134:140] == 0.0)

    # Returning Right frame (t=20) has zero velocity, non-zero centered pos
    assert traj[20, 127] == 1.0
    assert np.all(traj[20, 134:137] == 0.0)
    assert np.any(traj[20, 137:140] != 0.0)


def test_mirror_sequence_symmetry_and_double_mirror_identity(golden_cases):
    for case_name in ["canonical_right_j_curve", "canonical_right_z_zigzag", "two_hand_partial_dropout"]:
        frames = golden_cases[case_name]["frames"]
        frames_128 = np.stack([normalize_frame(h) for h in frames], axis=0)
        anchors_8 = np.stack([extract_hand_anchors(h) for h in frames], axis=0)
        seq = build_trajectory_tensor(frames_128, anchors_8)

        mirrored = mirror_sequence(seq)
        assert mirrored.dtype == np.float32
        assert mirrored.shape == seq.shape

        # Static 0..127 must match Phase 2 mirror_normalized_tensor frame-by-frame
        for t in range(TRAJECTORY_WINDOW_SIZE):
            np.testing.assert_allclose(
                mirrored[t, :128],
                mirror_normalized_tensor(seq[t, :128]),
                atol=1e-6,
            )

        # Double mirroring restores exact original sequence
        double_mirrored = mirror_sequence(mirrored)
        np.testing.assert_allclose(double_mirrored, seq, atol=1e-6)


def test_mirror_sequence_single_right_hand_motion_swap(golden_cases):
    frames = golden_cases["canonical_right_z_zigzag"]["frames"]
    frames_128 = np.stack([normalize_frame(h) for h in frames], axis=0)
    anchors_8 = np.stack([extract_hand_anchors(h) for h in frames], axis=0)
    seq = build_trajectory_tensor(frames_128, anchors_8)

    mirrored = mirror_sequence(seq)

    # Right-hand Slot 1 moves to Left-hand Slot 0; Slot 1 is cleared
    assert np.all(mirrored[:, 127] == 0.0)
    assert np.all(mirrored[:, 134:140] == 0.0)
    assert np.all(mirrored[:, 63] == 1.0)

    # x velocity and x centered position negated; y/z preserved
    np.testing.assert_allclose(mirrored[:, 128], -seq[:, 134], atol=1e-6)
    np.testing.assert_allclose(mirrored[:, 129:131], seq[:, 135:137], atol=1e-6)
    np.testing.assert_allclose(mirrored[:, 131], -seq[:, 137], atol=1e-6)
    np.testing.assert_allclose(mirrored[:, 132:134], seq[:, 138:140], atol=1e-6)


def test_finite_and_shape_validation():
    valid_frames = np.zeros((4, 128), dtype=np.float32)
    valid_frames[:, 127] = 1.0
    valid_anchors = np.ones((4, 8), dtype=np.float32)

    bad_frames = valid_frames.copy()
    bad_frames[1, 10] = np.nan
    with pytest.raises(ValueError):
        build_trajectory_tensor(bad_frames, valid_anchors)

    bad_anchors = valid_anchors.copy()
    bad_anchors[2, 4] = np.inf
    with pytest.raises(ValueError):
        build_trajectory_tensor(valid_frames, bad_anchors)

    with pytest.raises(ValueError):
        build_trajectory_tensor(np.zeros((4, 64), dtype=np.float32), valid_anchors)

    with pytest.raises(ValueError):
        build_trajectory_tensor(valid_frames, np.zeros((3, 8), dtype=np.float32))

    bad_seq = np.zeros((4, 140), dtype=np.float32)
    bad_seq[0, 128] = np.nan
    with pytest.raises(ValueError):
        mirror_sequence(bad_seq)

    bad_hand = [
        {
            "handedness": "Right",
            "score": 0.9,
            "landmarks": [{"x": float("nan"), "y": 0.5, "z": 0.0}] * 21,
        }
    ]
    with pytest.raises(ValueError):
        extract_hand_anchors(bad_hand)


def test_recorder_parse_args_and_labels():
    assert TARGET_DYNAMIC_LABELS == ("J", "Z", "Non-Dynamic")

    defaults = parse_args([])
    assert defaults.output_dir == Path("data/raw/dynamic_letters")
    assert defaults.signer_id == "signer_01"
    assert defaults.label == "all"
    assert defaults.frames_per_clip == 24
    assert defaults.camera_index == 0
    assert defaults.model_path == Path("frontend/public/models/hand_landmarker.task")

    custom = parse_args(
        [
            "--output-dir",
            "/tmp/dyn",
            "--signer-id",
            "dev_02",
            "--label",
            "Z",
            "--frames-per-clip",
            "16",
            "--camera-index",
            "1",
        ]
    )
    assert custom.output_dir == Path("/tmp/dyn")
    assert custom.signer_id == "dev_02"
    assert custom.label == "Z"
    assert custom.frames_per_clip == 16
    assert custom.camera_index == 1


def test_recorder_validate_clip_payload_rejects_bad_inputs():
    valid_frames = np.zeros((24, 128), dtype=np.float32)
    valid_frames[:, 127] = 1.0
    valid_anchors = np.ones((24, 8), dtype=np.float32)

    validate_clip_payload(valid_frames, valid_anchors, "J")
    validate_clip_payload(valid_frames, valid_anchors, "Z")
    validate_clip_payload(valid_frames, valid_anchors, "Non-Dynamic")

    with pytest.raises(ValueError):
        validate_clip_payload(valid_frames, valid_anchors, "A")

    with pytest.raises(ValueError):
        validate_clip_payload(np.zeros((24, 64), dtype=np.float32), valid_anchors, "J")

    with pytest.raises(ValueError):
        validate_clip_payload(valid_frames, np.zeros((23, 8), dtype=np.float32), "J")

    nan_frames = valid_frames.copy()
    nan_frames[5, 3] = np.nan
    with pytest.raises(ValueError):
        validate_clip_payload(nan_frames, valid_anchors, "Z")

    inf_anchors = valid_anchors.copy()
    inf_anchors[0, 7] = np.inf
    with pytest.raises(ValueError):
        validate_clip_payload(valid_frames, inf_anchors, "J")


def test_recorder_save_landmark_clip_schema_and_privacy(tmp_path: Path):
    frames = np.full((24, 128), 0.25, dtype=np.float32)
    anchors = np.full((24, 8), 0.15, dtype=np.float32)

    saved_path = save_landmark_clip(
        output_dir=tmp_path,
        frames_128=frames,
        anchors_8=anchors,
        label="J",
        signer_id="dev_01",
        take_id="take_0001",
    )

    assert saved_path.exists()
    assert saved_path.suffix == ".npz"

    # Must load strictly with allow_pickle=False and contain zero raw image/video arrays
    with np.load(saved_path, allow_pickle=False) as loaded:
        assert set(loaded.files) == {"frames_128", "anchors_8", "label", "signer_id", "take_id"}
        assert loaded["frames_128"].dtype == np.float32
        assert loaded["anchors_8"].dtype == np.float32
        assert loaded["frames_128"].shape == (24, 128)
        assert loaded["anchors_8"].shape == (24, 8)
        np.testing.assert_allclose(loaded["frames_128"], frames)
        np.testing.assert_allclose(loaded["anchors_8"], anchors)
        assert str(loaded["label"]) == "J"
        assert str(loaded["signer_id"]) == "dev_01"
        assert str(loaded["take_id"]) == "take_0001"

    # Reject path traversal tokens in metadata identifiers
    with pytest.raises(ValueError):
        save_landmark_clip(tmp_path, frames, anchors, "Z", "../escape", "take_1")

    # Verify zero video or image artifacts written
    media_files = [
        p for p in tmp_path.rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".jpg", ".png"}
    ]
    assert media_files == []


def test_recorder_evaluates_unflipped_mediapipe_frames():
    src = inspect.getsource(record_dynamic_clips)
    detect_idx = src.index("detect_for_video")
    flip_idx = src.index("cv2.flip")
    imshow_idx = src.index("cv2.imshow")

    assert detect_idx < flip_idx < imshow_idx, (
        "MediaPipe detect_for_video must evaluate unflipped camera frames before cv2.flip is "
        "applied solely to the cv2.imshow display preview"
    )
    assert "display_frame = cv2.flip(frame, 1)" in src
    assert "VideoWriter" not in src
    assert "imwrite" not in src
