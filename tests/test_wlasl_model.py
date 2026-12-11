"""Unit tests for WlaslBiGRU model, tracer slice, and WLASL100 dataset preparation."""

from pathlib import Path
import numpy as np
import torch

from asl.features import build_trajectory_tensor, resample_clip_to_fixed_length
from asl.models import (
    DEFAULT_WLASL_DROPOUT,
    DEFAULT_WLASL_HIDDEN_DIM,
    WLASL_INPUT_DIM,
    WLASL_NUM_CLASSES,
    WLASL_SEQUENCE_LENGTH,
    WlaslBiGRU,
)
from scripts.data.prepare_wlasl_data import (
    WLASL100_DEFAULT_GLOSSES,
    generate_synthetic_wlasl_dataset,
    prepare_wlasl_dataset,
)


def test_wlasl_bigru_constants_and_architecture():
    assert WLASL_SEQUENCE_LENGTH == 32
    assert WLASL_INPUT_DIM == 140
    assert WLASL_NUM_CLASSES == 100
    assert DEFAULT_WLASL_HIDDEN_DIM == 128
    assert DEFAULT_WLASL_DROPOUT == 0.25

    model = WlaslBiGRU()
    assert model.input_dim == 140
    assert model.hidden_dim == 128
    assert model.num_classes == 100
    assert model.dropout_rate == 0.25

    assert isinstance(model.gru, torch.nn.GRU)
    assert model.gru.bidirectional is True
    assert model.gru.num_layers == 2
    assert model.gru.batch_first is True
    assert isinstance(model.attn, torch.nn.Linear)
    assert model.attn.in_features == DEFAULT_WLASL_HIDDEN_DIM * 2
    assert model.attn.out_features == 1


def test_wlasl_bigru_forward_shapes_and_gradients():
    model = WlaslBiGRU()
    model.eval()
    for batch_size in (1, 2, 4, 8):
        x = torch.randn(batch_size, WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM, dtype=torch.float32)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (batch_size, WLASL_NUM_CLASSES)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()

    model.train()
    x = torch.randn(4, WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM, dtype=torch.float32)
    y = torch.randint(0, WLASL_NUM_CLASSES, (4,), dtype=torch.long)
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_tracer_resampler_to_wlasl_bigru_end_to_end():
    rng = np.random.RandomState(123)
    trajs = []
    for n_frames in (12, 48):
        frames = rng.uniform(-0.5, 0.5, size=(n_frames, 128)).astype(np.float32)
        frames[:, 63] = 0.0
        frames[:, 127] = 1.0
        anchors = rng.uniform(0.1, 0.9, size=(n_frames, 8)).astype(np.float32)
        f32, a32 = resample_clip_to_fixed_length(frames, anchors)
        trajs.append(build_trajectory_tensor(f32, a32))

    batch = torch.from_numpy(np.stack(trajs, axis=0))
    model = WlaslBiGRU()
    model.train()
    logits = model(batch)
    assert logits.shape == (2, WLASL_NUM_CLASSES)
    assert torch.isfinite(logits).all()

    y = torch.tensor([3, 42], dtype=torch.long)
    loss = torch.nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    assert torch.isfinite(loss)


def test_wlasl100_default_glosses_list():
    assert len(WLASL100_DEFAULT_GLOSSES) == 100
    assert len(set(WLASL100_DEFAULT_GLOSSES)) == 100
    assert all(isinstance(g, str) and g == g.lower() and len(g) > 0 for g in WLASL100_DEFAULT_GLOSSES)


def test_generate_synthetic_wlasl_dataset_shapes_and_signer_isolation(tmp_path: Path):
    out_dir = tmp_path / "wlasl100"
    counts = generate_synthetic_wlasl_dataset(
        output_dir=out_dir,
        num_signers=6,
        clips_per_class_per_signer=1,
        ood_clips=12,
        seed=42,
    )
    assert counts["train"] > 0
    assert counts["val"] > 0
    assert counts["test"] > 0
    assert counts["ood_val"] == 12

    signer_sets = {}
    for split in ("train", "val", "test"):
        with np.load(out_dir / f"{split}.npz", allow_pickle=False) as d:
            assert d["features"].dtype == np.float32
            assert d["features"].ndim == 3
            assert d["features"].shape[1:] == (WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM)
            assert np.all(np.isfinite(d["features"]))
            assert d["labels"].dtype == np.int64
            assert len(d["classes"]) == WLASL_NUM_CLASSES
            assert list(d["classes"]) == list(WLASL100_DEFAULT_GLOSSES)
            signer_sets[split] = set(str(s) for s in d["signer_ids"])

    assert signer_sets["train"].isdisjoint(signer_sets["val"])
    assert signer_sets["train"].isdisjoint(signer_sets["test"])
    assert signer_sets["val"].isdisjoint(signer_sets["test"])

    with np.load(out_dir / "ood_val.npz", allow_pickle=False) as ood:
        assert ood["features"].shape == (12, WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM)
        assert np.all(np.isfinite(ood["features"]))


def test_prepare_wlasl_dataset_real_npz_signer_isolation(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "prepared"
    rng = np.random.RandomState(7)

    glosses = ["book", "drink", "chair"]
    signers = ["s0", "s1", "s2", "s3", "s4"]
    for s_idx, signer in enumerate(signers):
        for g in glosses:
            clip_dir = raw_dir / g
            clip_dir.mkdir(parents=True, exist_ok=True)
            n_frames = 15 + s_idx * 3
            f = rng.uniform(-0.4, 0.4, size=(n_frames, 128)).astype(np.float32)
            f[:, 63] = 0.0
            f[:, 127] = 1.0
            a = rng.uniform(0.2, 0.8, size=(n_frames, 8)).astype(np.float32)
            np.savez_compressed(
                clip_dir / f"{signer}_{g}.npz",
                frames_128=f,
                anchors_8=a,
                gloss=np.asarray(g),
                signer_id=np.asarray(signer),
            )

    counts = prepare_wlasl_dataset(raw_dir=raw_dir, output_dir=out_dir, seed=42)
    assert counts["train"] > 0 and counts["val"] > 0 and counts["test"] > 0

    signer_sets = {}
    for split in ("train", "val", "test"):
        with np.load(out_dir / f"{split}.npz", allow_pickle=False) as d:
            assert d["features"].shape[1:] == (WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM)
            assert list(d["classes"]) == sorted(glosses)
            signer_sets[split] = set(str(s) for s in d["signer_ids"])

    assert signer_sets["train"].isdisjoint(signer_sets["val"])
    assert signer_sets["train"].isdisjoint(signer_sets["test"])
    assert signer_sets["val"].isdisjoint(signer_sets["test"])
