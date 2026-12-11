import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch

from asl.features.normalization import FEATURE_VECTOR_SIZE
from asl.features.trajectory import TRAJECTORY_FEATURE_DIM, TRAJECTORY_WINDOW_SIZE
from asl.models import (
    DEFAULT_DYNAMIC_DROPOUT,
    DEFAULT_DYNAMIC_HIDDEN_DIM,
    DYNAMIC_CLASSES,
    DYNAMIC_INPUT_DIM,
    DYNAMIC_NUM_CLASSES,
    DYNAMIC_SEQUENCE_LENGTH,
    DynamicJZGRU,
)
from scripts.data.prepare_dynamic_data import (
    _load_recorded_clips,
    _split_recorded_clips_by_group,
    prepare_dynamic_datasets,
    synthesize_j_trajectory,
    synthesize_negative_trajectory,
    synthesize_z_trajectory,
)
from scripts.train.train_dynamic import (
    evaluate_dynamic_model,
    load_dynamic_partition,
    run_training_pipeline,
    train_dynamic_model,
)


def _make_hand_frame(slot: int, seed: int) -> np.ndarray:
    """Create a deterministic normalized 128-float single-hand frame for slot 0 or 1."""
    rng = np.random.RandomState(seed)
    frame = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
    off = 0 if slot == 0 else 64
    pts = rng.uniform(-0.8, 0.8, size=(21, 3)).astype(np.float32)
    pts[0] = 0.0
    pts[9] = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    frame[off : off + 63] = pts.reshape(-1)
    frame[off + 63] = np.float32(1.0)
    return frame


def test_dynamic_jz_gru_construction_and_constants():
    assert DYNAMIC_SEQUENCE_LENGTH == 24
    assert DYNAMIC_INPUT_DIM == 140
    assert DYNAMIC_NUM_CLASSES == 3
    assert DEFAULT_DYNAMIC_HIDDEN_DIM == 64
    assert DEFAULT_DYNAMIC_DROPOUT == 0.2
    assert DYNAMIC_CLASSES == ["J", "Z", "Non-Dynamic"]

    model = DynamicJZGRU()
    assert model.input_dim == 140
    assert model.hidden_dim == 64
    assert model.num_classes == 3
    assert model.dropout_rate == 0.2

    assert isinstance(model.proj[0], torch.nn.Linear)
    assert model.proj[0].in_features == 140
    assert model.proj[0].out_features == 64
    assert isinstance(model.proj[1], torch.nn.ReLU)
    assert isinstance(model.proj[2], torch.nn.Dropout)
    assert model.proj[2].p == 0.2

    assert isinstance(model.gru, torch.nn.GRU)
    assert model.gru.input_size == 64
    assert model.gru.hidden_size == 64
    assert model.gru.num_layers == 1
    assert model.gru.batch_first is True

    assert isinstance(model.head, torch.nn.Linear)
    assert model.head.in_features == 64
    assert model.head.out_features == 3


def test_dynamic_jz_gru_forward_shapes():
    model = DynamicJZGRU()
    model.eval()

    for batch_size in [1, 4, 16, 64]:
        x = torch.randn(
            batch_size, DYNAMIC_SEQUENCE_LENGTH, DYNAMIC_INPUT_DIM, dtype=torch.float32
        )
        with torch.no_grad():
            out = model(x)
        assert out.shape == (batch_size, DYNAMIC_NUM_CLASSES)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()


def test_dynamic_jz_gru_backward_gradient():
    model = DynamicJZGRU()
    model.train()

    batch_size = 8
    x = torch.randn(
        batch_size, DYNAMIC_SEQUENCE_LENGTH, DYNAMIC_INPUT_DIM, dtype=torch.float32
    )
    y = torch.randint(0, DYNAMIC_NUM_CLASSES, (batch_size,), dtype=torch.long)
    criterion = torch.nn.CrossEntropyLoss()

    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


def test_synthetic_trajectory_generators_build_valid_tensors():
    rng = np.random.RandomState(42)
    i_frame = _make_hand_frame(slot=1, seed=10)
    d_frame = _make_hand_frame(slot=0, seed=20)

    j_seq = synthesize_j_trajectory(i_frame, rng)
    z_seq = synthesize_z_trajectory(d_frame, rng)
    hold_seq = synthesize_negative_trajectory(i_frame, rng, neg_type="static_hold")
    bounce_seq = synthesize_negative_trajectory(d_frame, rng, neg_type="lateral_bounce")
    partial_j = synthesize_negative_trajectory(i_frame, rng, neg_type="partial_j")
    partial_z = synthesize_negative_trajectory(d_frame, rng, neg_type="partial_z")
    trans_seq = synthesize_negative_trajectory(
        i_frame, rng, neg_type="transition", secondary_frame_128=d_frame
    )
    idle_seq = synthesize_negative_trajectory(np.zeros(128, dtype=np.float32), rng, neg_type="idle")

    for seq in (j_seq, z_seq, hold_seq, bounce_seq, partial_j, partial_z, trans_seq, idle_seq):
        assert seq.dtype == np.float32
        assert seq.shape == (TRAJECTORY_WINDOW_SIZE, TRAJECTORY_FEATURE_DIM)
        assert np.all(np.isfinite(seq))

    # Active trajectories must produce non-zero motion features in indices 128..139
    assert np.any(j_seq[:, 134:140] != 0.0)
    assert np.any(z_seq[:, 128:134] != 0.0)
    assert np.any(bounce_seq[:, 128:134] != 0.0)
    # Lateral bounce x-excursion should dominate y-excursion
    assert float(np.max(np.abs(bounce_seq[:, 131]))) > float(np.max(np.abs(bounce_seq[:, 132])))


def test_prepare_dynamic_datasets_preserves_split_and_take_isolation(tmp_path: Path):
    features_dir = tmp_path / "features"
    recorded_dir = tmp_path / "recorded"
    output_dir = tmp_path / "out"
    features_dir.mkdir()
    recorded_dir.mkdir()

    classes = np.array(["A", "D", "I", "nothing"])

    # Assign disjoint constant marker values at landmark 1 x-coord per split to detect leakage
    split_markers = {"train": 0.11, "val": 0.44, "test": 0.88}
    for split, marker in split_markers.items():
        feats = []
        lbls = []
        for cls_idx, cls_name in enumerate(classes):
            for k in range(6):
                vec = np.zeros(128, dtype=np.float32)
                if cls_name != "nothing":
                    vec[64:127] = 0.05 * (k + 1)
                    vec[64:67] = 0.0  # P0
                    vec[64 + 3] = np.float32(marker)  # unique split signature at P1.x
                    vec[64 + 28] = -1.0  # P9
                    vec[127] = 1.0
                feats.append(vec)
                lbls.append(cls_idx)
        np.savez_compressed(
            features_dir / f"alphabet_{split}.npz",
            features=np.stack(feats).astype(np.float32),
            labels=np.asarray(lbls, dtype=np.int64),
            classes=classes,
        )

    # Create recorded clips across 6 takes of 1 signer (testing take_id GroupShuffleSplit fallback)
    for idx in range(6):
        take_id = f"take_{idx:02d}"
        marker = np.float32(0.20 + 0.10 * idx)
        f = np.zeros((24, 128), dtype=np.float32)
        f[:, 64 + 6] = marker  # P2.x signature per take_id
        f[:, 127] = 1.0
        a = np.zeros((24, 8), dtype=np.float32)
        a[:, 4] = np.linspace(0.3, 0.5, 24, dtype=np.float32)
        a[:, 5] = np.linspace(0.3, 0.6, 24, dtype=np.float32)
        a[:, 7] = 0.15
        np.savez_compressed(
            recorded_dir / f"clip_{idx}.npz",
            frames_128=f,
            anchors_8=a,
            label=np.asarray(["J", "Z", "Non-Dynamic"][idx % 3]),
            signer_id=np.asarray("single_signer"),
            take_id=np.asarray(take_id),
        )

    # Verify group split keeps all clips of a take_id/signer_id isolated
    loaded_clips = _load_recorded_clips(recorded_dir)
    grouped = _split_recorded_clips_by_group(loaded_clips, seed=42)
    train_takes = {c["take_id"] for c in grouped["train"]}
    val_takes = {c["take_id"] for c in grouped["val"]}
    test_takes = {c["take_id"] for c in grouped["test"]}
    assert train_takes.isdisjoint(val_takes)
    assert train_takes.isdisjoint(test_takes)
    assert val_takes.isdisjoint(test_takes)

    summary = prepare_dynamic_datasets(
        features_dir=features_dir,
        recorded_dir=recorded_dir,
        output_dir=output_dir,
        j_per_source=2,
        z_per_source=2,
        neg_ratio=1.2,
        seed=42,
    )
    assert set(summary.keys()) == {"train", "val", "test"}

    recorded_sigs_by_split = {}
    for split in ("train", "val", "test"):
        out_path = output_dir / f"dynamic_{split}.npz"
        assert out_path.exists()
        with np.load(out_path, allow_pickle=False) as d:
            assert d["features"].dtype == np.float32
            assert d["features"].ndim == 3
            assert d["features"].shape[1:] == (24, 140)
            assert d["labels"].dtype == np.int64
            assert list(d["classes"]) == DYNAMIC_CLASSES
            assert np.all(np.isfinite(d["features"]))
            # Verify recorded P2.x markers (abs because mirror_sequence flips sign & swaps slots)
            rec_mask = d["sample_tags"] == "recorded"
            if np.any(rec_mask):
                recorded_sigs_by_split[split] = (
                    {round(float(abs(v)), 2) for v in d["features"][rec_mask, 0, 64 + 6]}
                    | {round(float(abs(v)), 2) for v in d["features"][rec_mask, 0, 6]}
                ) - {0.0}

    assert recorded_sigs_by_split.get("train", set()).isdisjoint(
        recorded_sigs_by_split.get("val", set())
    )
    assert recorded_sigs_by_split.get("train", set()).isdisjoint(
        recorded_sigs_by_split.get("test", set())
    )
    assert recorded_sigs_by_split.get("val", set()).isdisjoint(
        recorded_sigs_by_split.get("test", set())
    )

    # Also verify synthetic source handshape markers never cross train/val/test partitions
    for split, expected_marker in split_markers.items():
        with np.load(output_dir / f"dynamic_{split}.npz", allow_pickle=False) as d:
            syn_j_mask = d["sample_tags"] == "J"
            j_markers = np.maximum(
                np.abs(d["features"][syn_j_mask, 0, 64 + 3]),
                np.abs(d["features"][syn_j_mask, 0, 3]),
            )
            assert np.allclose(j_markers, expected_marker, atol=0.12)
            for other_split, other_marker in split_markers.items():
                if other_split != split:
                    assert not np.any(np.isclose(j_markers, other_marker, atol=0.05))


def test_load_dynamic_partition_validation(tmp_path: Path):
    bad_shape_path = tmp_path / "bad_shape.npz"
    np.savez_compressed(
        bad_shape_path,
        features=np.zeros((4, 12, 140), dtype=np.float32),
        labels=np.zeros(4, dtype=np.int64),
        classes=np.array(DYNAMIC_CLASSES),
    )
    with pytest.raises(ValueError):
        load_dynamic_partition(bad_shape_path)

    nan_path = tmp_path / "nan.npz"
    bad_feats = np.zeros((4, 24, 140), dtype=np.float32)
    bad_feats[1, 3, 5] = np.nan
    np.savez_compressed(
        nan_path,
        features=bad_feats,
        labels=np.zeros(4, dtype=np.int64),
        classes=np.array(DYNAMIC_CLASSES),
    )
    with pytest.raises(ValueError):
        load_dynamic_partition(nan_path)


def test_dynamic_training_convergence_and_pipeline_on_synthetic_minibatches(tmp_path: Path):
    features_dir = tmp_path / "features"
    models_dir = tmp_path / "models"
    features_dir.mkdir()

    rng = np.random.RandomState(7)
    i_frame = _make_hand_frame(slot=1, seed=101)
    d_frame = _make_hand_frame(slot=1, seed=202)

    def _build_split(n_per_class: int, split_rng: np.random.RandomState):
        xs, ys, tags = [], [], []
        for _ in range(n_per_class):
            xs.append(synthesize_j_trajectory(i_frame, split_rng))
            ys.append(0)
            tags.append("J")
            xs.append(synthesize_z_trajectory(d_frame, split_rng))
            ys.append(1)
            tags.append("Z")
            xs.append(synthesize_negative_trajectory(i_frame, split_rng, neg_type="static_hold"))
            ys.append(2)
            tags.append("static_i_hold")
            xs.append(synthesize_negative_trajectory(d_frame, split_rng, neg_type="lateral_bounce"))
            ys.append(2)
            tags.append("lateral_d_bounce")
        return (
            np.stack(xs, axis=0).astype(np.float32),
            np.asarray(ys, dtype=np.int64),
            np.asarray(tags, dtype="<U24"),
        )

    for split_name, count in (("train", 36), ("val", 12), ("test", 12)):
        fx, fy, ft = _build_split(count, rng)
        np.savez_compressed(
            features_dir / f"dynamic_{split_name}.npz",
            features=fx,
            labels=fy,
            classes=np.array(DYNAMIC_CLASSES),
            sample_tags=ft,
        )

    metrics = run_training_pipeline(
        features_dir=features_dir,
        models_dir=models_dir,
        epochs=25,
        batch_size=16,
        patience=8,
        seed=42,
    )
    assert metrics["macro_f1"] >= 0.90
    assert metrics["non_dynamic_fp_rate"] < 0.02
    assert (models_dir / "dynamic_jz.pth").exists()
    assert (models_dir / "dynamic_jz_metrics.json").exists()

    # Reload via load_dynamic_partition & evaluate_dynamic_model directly
    test_x, test_y, classes = load_dynamic_partition(features_dir / "dynamic_test.npz")
    reloaded = DynamicJZGRU()
    reloaded.load_state_dict(
        torch.load(models_dir / "dynamic_jz.pth", map_location="cpu", weights_only=True)
    )
    re_eval = evaluate_dynamic_model(reloaded, test_x, test_y, classes)
    assert re_eval["macro_f1"] >= 0.90
    assert re_eval["non_dynamic_fp_rate"] < 0.02


def test_trained_dynamic_metrics_meet_alp02_thresholds():
    metrics_path = Path("data/models/dynamic_jz_metrics.json")
    checkpoint_path = Path("data/models/dynamic_jz.pth")
    if not metrics_path.exists():
        pytest.skip("data/models/dynamic_jz_metrics.json not generated yet")

    assert checkpoint_path.exists()
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert metrics["classes"] == DYNAMIC_CLASSES
    assert metrics["macro_f1"] >= 0.90
    assert metrics["non_dynamic_fp_rate"] < 0.02
    if metrics.get("static_id_hold_fp_rate") is not None:
        assert metrics["static_id_hold_fp_rate"] < 0.02
    if metrics.get("lateral_bounce_fp_rate") is not None:
        assert metrics["lateral_bounce_fp_rate"] < 0.02


def test_alp02_gates_raise_value_error_under_python_o():
    """Verify ALP-02 quality gates cannot be stripped under python -O (WR-05, T-03-16)."""
    code = (
        "import torch\n"
        "from asl.models import DYNAMIC_CLASSES, DynamicJZGRU\n"
        "from scripts.train.train_dynamic import evaluate_dynamic_model\n"
        "torch.manual_seed(0)\n"
        "model = DynamicJZGRU()\n"
        "x = torch.zeros((6, 24, 140), dtype=torch.float32)\n"
        "y = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)\n"
        "try:\n"
        "    evaluate_dynamic_model(model, x, y, DYNAMIC_CLASSES, min_macro_f1=1.1)\n"
        "except ValueError as exc:\n"
        "    assert 'ALP-02 VIOLATION' in str(exc), str(exc)\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python -O gate failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"

