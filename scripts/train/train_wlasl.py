#!/usr/bin/env python3
"""
scripts/train_wlasl.py
PyTorch WlaslBiGRU training, Macro-F1 evaluation, and OOD MSP/entropy threshold calibration.

Loads leak-free .npz archives with allow_pickle=False, trains WlaslBiGRU with
CrossEntropyLoss(label_smoothing=0.1) and AdamW, enforces finite loss/parameters,
calibrates MSP and normalized Shannon entropy thresholds on validation ID vs held-out
OOD clips, and saves wlasl100_classifier.pth, wlasl100_classes.json, and wlasl100_metrics.json.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from asl.models.wlasl_classifier import (
    WLASL_INPUT_DIM,
    WLASL_NUM_CLASSES,
    WLASL_SEQUENCE_LENGTH,
    WlaslBiGRU,
)
from scripts.data.prepare_wlasl_data import WLASL100_DEFAULT_GLOSSES


def load_wlasl_partition(npz_path: Path) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """
    Load (N, 32, 140) features, int64 labels, and class list from a WLASL .npz archive
    strictly using allow_pickle=False (T-04-02).
    """
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"WLASL feature archive not found at {path}")

    with np.load(path, allow_pickle=False) as data:
        features_np = np.asarray(data["features"], dtype=np.float32)
        labels_np = np.asarray(data["labels"], dtype=np.int64)
        classes = [str(c) for c in data["classes"]]

    if features_np.ndim != 3 or features_np.shape[1:] != (
        WLASL_SEQUENCE_LENGTH,
        WLASL_INPUT_DIM,
    ):
        raise ValueError(
            f"Expected features shape (N, {WLASL_SEQUENCE_LENGTH}, {WLASL_INPUT_DIM}) "
            f"in {path}, got {features_np.shape}"
        )
    if labels_np.ndim != 1 or labels_np.shape[0] != features_np.shape[0]:
        raise ValueError(
            f"Expected labels shape ({features_np.shape[0]},) in {path}, got {labels_np.shape}"
        )
    if not np.all(np.isfinite(features_np)):
        raise ValueError(f"Non-finite feature values detected in {path}")
    if len(classes) < 2:
        raise ValueError(f"Expected at least 2 classes in {path}, got {len(classes)}")
    if labels_np.size > 0 and (int(np.min(labels_np)) < 0 or int(np.max(labels_np)) >= len(classes)):
        raise ValueError(
            f"Label indices in {path} out of bounds for {len(classes)} classes "
            f"(min={int(np.min(labels_np))}, max={int(np.max(labels_np))})"
        )

    return torch.from_numpy(features_np).float(), torch.from_numpy(labels_np).long(), classes


def _compute_msp_and_entropy(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Maximum Softmax Probability and normalized Shannon entropy [0, 1]."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    msp = np.max(probs, axis=1)
    num_classes = probs.shape[1]
    max_entropy = float(np.log(max(num_classes, 2)))
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1) / max_entropy
    return msp.astype(np.float32), entropy.astype(np.float32)


def calibrate_ood_thresholds(
    model: WlaslBiGRU,
    val_features: torch.Tensor,
    ood_features: Optional[torch.Tensor] = None,
    default_msp: float = 0.55,
    default_entropy: float = 0.55,
) -> Dict[str, float]:
    """
    Calibrate MSP and normalized Shannon entropy thresholds using validation ID clips
    and optional held-out non-WLASL/resting OOD clips.
    """
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        id_logits = model(val_features.to(device)).cpu().numpy()
    id_msp, id_ent = _compute_msp_and_entropy(id_logits)

    if ood_features is None or ood_features.shape[0] == 0:
        return {
            "msp_threshold": float(default_msp),
            "entropy_threshold": float(default_entropy),
            "id_mean_msp": float(np.mean(id_msp)),
            "id_mean_entropy": float(np.mean(id_ent)),
            "ood_rejection_rate": 0.0,
            "id_acceptance_rate": float(np.mean((id_msp >= default_msp) & (id_ent <= default_entropy))),
        }

    with torch.no_grad():
        ood_logits = model(ood_features.to(device)).cpu().numpy()
    ood_msp, ood_ent = _compute_msp_and_entropy(ood_logits)

    best_score = -1.0
    best_msp = float(default_msp)
    best_ent = float(default_entropy)
    best_id_acc = 0.0
    best_ood_rej = 0.0

    for msp_cand in (0.35, 0.45, 0.55, 0.65, 0.75):
        for ent_cand in (0.35, 0.45, 0.55, 0.65, 0.75):
            id_accept = float(np.mean((id_msp >= msp_cand) & (id_ent <= ent_cand)))
            ood_reject = float(np.mean((ood_msp < msp_cand) | (ood_ent > ent_cand)))
            balanced = 0.5 * (id_accept + ood_reject)
            if balanced > best_score:
                best_score = balanced
                best_msp = float(msp_cand)
                best_ent = float(ent_cand)
                best_id_acc = id_accept
                best_ood_rej = ood_reject

    return {
        "msp_threshold": best_msp,
        "entropy_threshold": best_ent,
        "id_mean_msp": float(np.mean(id_msp)),
        "id_mean_entropy": float(np.mean(id_ent)),
        "ood_mean_msp": float(np.mean(ood_msp)),
        "ood_mean_entropy": float(np.mean(ood_ent)),
        "id_acceptance_rate": best_id_acc,
        "ood_rejection_rate": best_ood_rej,
    }


def train_wlasl_model(
    features_dir: Path = Path("data/features/wlasl100"),
    models_dir: Path = Path("data/models"),
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train WlaslBiGRU with label smoothing (0.1), AdamW, finite-loss enforcement,
    and gradient clipping (max_norm=5.0). Saves checkpoint, classes JSON, and metrics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    features_dir = Path(features_dir)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, classes = load_wlasl_partition(features_dir / "train.npz")
    val_x, val_y, val_classes = load_wlasl_partition(features_dir / "val.npz")
    if val_classes != classes:
        raise ValueError("Class list mismatch between train.npz and val.npz")

    test_path = features_dir / "test.npz"
    test_x, test_y = (None, None)
    if test_path.exists():
        test_x, test_y, test_classes = load_wlasl_partition(test_path)
        if test_classes != classes:
            raise ValueError("Class list mismatch between train.npz and test.npz")

    ood_path = features_dir / "ood_val.npz"
    ood_x: Optional[torch.Tensor] = None
    if ood_path.exists():
        with np.load(ood_path, allow_pickle=False) as d:
            ood_np = np.asarray(d["features"], dtype=np.float32)
            if ood_np.ndim == 3 and ood_np.shape[1:] == (WLASL_SEQUENCE_LENGTH, WLASL_INPUT_DIM):
                ood_x = torch.from_numpy(ood_np).float()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WlaslBiGRU(
        input_dim=WLASL_INPUT_DIM,
        num_classes=len(classes),
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)

    best_val_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            if not torch.isfinite(loss):
                raise ValueError(
                    f"Non-finite training loss encountered at epoch {epoch}: {loss.item()}"
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x.to(device)).cpu().numpy()
        val_preds = np.argmax(val_logits, axis=1)
        val_f1 = float(f1_score(val_y.numpy(), val_preds, average="macro", zero_division=0))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu").eval()

    for param_name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ValueError(f"Non-finite model parameter '{param_name}' after training")

    with torch.no_grad():
        val_preds = np.argmax(model(val_x).numpy(), axis=1)
    val_macro_f1 = float(f1_score(val_y.numpy(), val_preds, average="macro", zero_division=0))
    val_acc = float(accuracy_score(val_y.numpy(), val_preds))

    test_macro_f1 = None
    test_acc = None
    if test_x is not None and test_y is not None and test_x.shape[0] > 0:
        with torch.no_grad():
            test_preds = np.argmax(model(test_x).numpy(), axis=1)
        test_macro_f1 = float(f1_score(test_y.numpy(), test_preds, average="macro", zero_division=0))
        test_acc = float(accuracy_score(test_y.numpy(), test_preds))

    calibration = calibrate_ood_thresholds(model, val_x, ood_x)

    ckpt_path = models_dir / "wlasl100_classifier.pth"
    classes_path = models_dir / "wlasl100_classes.json"
    metrics_path = models_dir / "wlasl100_metrics.json"

    torch.save(model.state_dict(), ckpt_path)
    classes_path.write_text(json.dumps(classes, indent=2), encoding="utf-8")

    metrics: Dict[str, Any] = {
        "num_classes": len(classes),
        "classes": classes,
        "val_macro_f1": val_macro_f1,
        "val_accuracy": val_acc,
        "test_macro_f1": test_macro_f1,
        "test_accuracy": test_acc,
        "ood_calibration": calibration,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train WlaslBiGRU WLASL100 classifier.")
    parser.add_argument("--features-dir", type=Path, default=Path("data/features/wlasl100"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    metrics = train_wlasl_model(
        features_dir=args.features_dir,
        models_dir=args.models_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
    )
    print(
        f"Training complete: val_macro_f1={metrics['val_macro_f1']:.4f}, "
        f"msp_threshold={metrics['ood_calibration']['msp_threshold']}, "
        f"entropy_threshold={metrics['ood_calibration']['entropy_threshold']}"
    )


if __name__ == "__main__":
    main()
