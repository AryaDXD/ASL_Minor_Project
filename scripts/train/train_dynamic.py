#!/usr/bin/env python3
"""
scripts/train_dynamic.py
PyTorch DynamicJZGRU sequence classifier training, evaluation, and checkpoint serialization.

Trains DynamicJZGRU on leak-free (N, 24, 140) trajectory archives across 3 classes
["J", "Z", "Non-Dynamic"], validates finiteness and early stopping, asserts Macro-F1 >= 0.90
and < 2% false positives on Non-Dynamic / static 'I'/'D' holds and lateral bounces, and
writes data/models/dynamic_jz.pth + data/models/dynamic_jz_metrics.json.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

from asl.models.dynamic_jz import (
    DYNAMIC_CLASSES,
    DYNAMIC_INPUT_DIM,
    DYNAMIC_NUM_CLASSES,
    DYNAMIC_SEQUENCE_LENGTH,
    DynamicJZGRU,
)


def load_dynamic_partition(npz_path: Path) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """
    Load (N, 24, 140) features, int64 labels, and class list from a dynamic .npz archive
    strictly using allow_pickle=False (T-03-05).
    """
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Dynamic feature archive not found at {path}")

    with np.load(path, allow_pickle=False) as data:
        features_np = np.asarray(data["features"], dtype=np.float32)
        labels_np = np.asarray(data["labels"], dtype=np.int64)
        classes = [str(c) for c in data["classes"]]

    if features_np.ndim != 3 or features_np.shape[1:] != (
        DYNAMIC_SEQUENCE_LENGTH,
        DYNAMIC_INPUT_DIM,
    ):
        raise ValueError(
            f"Expected features shape (N, {DYNAMIC_SEQUENCE_LENGTH}, {DYNAMIC_INPUT_DIM}) "
            f"in {path}, got {features_np.shape}"
        )
    if labels_np.ndim != 1 or labels_np.shape[0] != features_np.shape[0]:
        raise ValueError(
            f"Expected labels shape ({features_np.shape[0]},) in {path}, got {labels_np.shape}"
        )
    if not np.all(np.isfinite(features_np)):
        raise ValueError(f"Non-finite feature values detected in {path}")
    if classes != DYNAMIC_CLASSES:
        raise ValueError(f"Expected classes {DYNAMIC_CLASSES} in {path}, got {classes}")

    return torch.from_numpy(features_np).float(), torch.from_numpy(labels_np).long(), classes


def _load_optional_sample_tags(npz_path: Path) -> Optional[np.ndarray]:
    """Load optional per-sample negative subtype tags with allow_pickle=False."""
    with np.load(npz_path, allow_pickle=False) as data:
        if "sample_tags" not in data.files:
            return None
        return np.asarray(data["sample_tags"], dtype=str)


def train_dynamic_model(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    classes: Optional[List[str]] = None,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
) -> Tuple[DynamicJZGRU, Dict[str, Any]]:
    """
    Train DynamicJZGRU using AdamW, CrossEntropyLoss, gradient clipping (max_norm=5.0),
    strict finite loss/parameter assertions (T-03-06), and validation early stopping.
    """
    target_classes = list(classes) if classes is not None else list(DYNAMIC_CLASSES)
    if len(target_classes) != DYNAMIC_NUM_CLASSES:
        raise ValueError(
            f"Expected {DYNAMIC_NUM_CLASSES} classes, got {len(target_classes)}"
        )

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DynamicJZGRU on device: {device}")

    model = DynamicJZGRU(
        input_dim=DYNAMIC_INPUT_DIM,
        num_classes=len(target_classes),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_dataset = TensorDataset(train_features, train_labels)
    val_dataset = TensorDataset(val_features, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_weights: Optional[Dict[str, torch.Tensor]] = None

    print(f"Beginning training ({epochs} max epochs, patience={patience})...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if not torch.isfinite(loss):
                raise ValueError(
                    f"Non-finite training loss encountered at epoch {epoch}: {loss.item()}"
                )
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for param_name, param in model.named_parameters():
                if not torch.isfinite(param).all():
                    raise ValueError(
                        f"Non-finite parameter weights detected in '{param_name}' at epoch {epoch}"
                    )

            train_loss += float(loss.item()) * batch_x.size(0)
            preds = logits.argmax(dim=-1)
            train_correct += int((preds == batch_y).sum().item())

        train_loss /= max(len(train_dataset), 1)
        train_acc = train_correct / max(len(train_dataset), 1)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                v_logits = model(vx)
                v_loss = criterion(v_logits, vy)
                if not torch.isfinite(v_loss):
                    raise ValueError(
                        f"Non-finite validation loss encountered at epoch {epoch}: {v_loss.item()}"
                    )
                val_loss += float(v_loss.item()) * vx.size(0)
                v_preds = v_logits.argmax(dim=-1)
                val_correct += int((v_preds == vy).sum().item())

        val_loss /= max(len(val_dataset), 1)
        val_acc = val_correct / max(len(val_dataset), 1)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best epoch was {best_epoch} (val_loss={best_val_loss:.4f})."
                )
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
        model = model.to(device)

    for param_name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ValueError(f"Non-finite parameter weights detected in '{param_name}' after training")

    return model, {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
    }


def evaluate_dynamic_model(
    model: DynamicJZGRU,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    classes: Optional[List[str]] = None,
    sample_tags: Optional[np.ndarray] = None,
    min_macro_f1: float = 0.90,
    max_non_dynamic_fp_rate: float = 0.02,
) -> Dict[str, Any]:
    """
    Evaluate DynamicJZGRU on unseen test sequences, compute Macro-F1 and confusion matrix,
    verify static 'I'/'D' holds and lateral bounces false-positive rate < 0.02, and assert
    Macro-F1 >= 0.90.
    """
    target_classes = list(classes) if classes is not None else list(DYNAMIC_CLASSES)
    device = next(model.parameters()).device
    model.eval()

    test_loader = DataLoader(TensorDataset(test_features, test_labels), batch_size=128, shuffle=False)
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits produced during dynamic model evaluation")
            all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            all_targets.extend(by.tolist())

    y_pred = np.asarray(all_preds, dtype=np.int64)
    y_true = np.asarray(all_targets, dtype=np.int64)
    label_indices = list(range(len(target_classes)))

    macro_f1 = float(f1_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0))
    macro_precision = float(
        precision_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    macro_recall = float(
        recall_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    accuracy = float((y_pred == y_true).mean())
    conf_mat = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=target_classes,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=target_classes,
        zero_division=0,
    )

    nd_idx = target_classes.index("Non-Dynamic")
    nd_mask = y_true == nd_idx
    if not np.any(nd_mask):
        raise ValueError("Test partition contains zero 'Non-Dynamic' samples for FP evaluation")

    non_dynamic_fp_rate = float((y_pred[nd_mask] != nd_idx).mean())
    non_dynamic_precision = float(report_dict["Non-Dynamic"]["precision"])

    subtype_fp_rates: Dict[str, float] = {}
    static_id_fp_rate: Optional[float] = None
    lateral_bounce_fp_rate: Optional[float] = None

    if sample_tags is not None and len(sample_tags) == len(y_true):
        tags_arr = np.asarray(sample_tags, dtype=str)
        for tag in sorted(set(tags_arr[nd_mask])):
            tag_mask = nd_mask & (tags_arr == tag)
            if np.any(tag_mask):
                subtype_fp_rates[str(tag)] = float((y_pred[tag_mask] != nd_idx).mean())

        hold_mask = nd_mask & np.isin(tags_arr, ["static_i_hold", "static_d_hold"])
        if np.any(hold_mask):
            static_id_fp_rate = float((y_pred[hold_mask] != nd_idx).mean())

        bounce_mask = nd_mask & np.isin(tags_arr, ["lateral_i_bounce", "lateral_d_bounce"])
        if np.any(bounce_mask):
            lateral_bounce_fp_rate = float((y_pred[bounce_mask] != nd_idx).mean())

    print("\n--- Dynamic J/Z Test Set Classification Report ---")
    print(report_text)
    print(f"Overall Test Accuracy:           {accuracy * 100:.2f}%")
    print(f"Macro Precision:                 {macro_precision:.4f}")
    print(f"Macro Recall:                    {macro_recall:.4f}")
    print(f"Macro F1 (>= {min_macro_f1:.2f}):              {macro_f1:.4f}")
    print(f"Non-Dynamic Precision:           {non_dynamic_precision:.4f}")
    print(f"Non-Dynamic FP Rate (< {max_non_dynamic_fp_rate:.2f}):    {non_dynamic_fp_rate:.4f}")
    if static_id_fp_rate is not None:
        print(f"Static I/D Hold FP Rate:         {static_id_fp_rate:.4f}")
    if lateral_bounce_fp_rate is not None:
        print(f"Lateral I/D Bounce FP Rate:      {lateral_bounce_fp_rate:.4f}")
    if subtype_fp_rates:
        print(f"Per-subtype Negative FP Rates:   {subtype_fp_rates}")

    if macro_f1 < min_macro_f1:
        raise ValueError(
            f"ALP-02 VIOLATION: Macro-F1 is {macro_f1:.4f}, below threshold {min_macro_f1}"
        )
    if non_dynamic_fp_rate >= max_non_dynamic_fp_rate:
        raise ValueError(
            f"ALP-02 VIOLATION: Non-Dynamic FP rate {non_dynamic_fp_rate:.4f} >= {max_non_dynamic_fp_rate}"
        )
    if static_id_fp_rate is not None and static_id_fp_rate >= max_non_dynamic_fp_rate:
        raise ValueError(
            f"ALP-02 VIOLATION: Static I/D hold FP rate {static_id_fp_rate:.4f} >= {max_non_dynamic_fp_rate}"
        )
    if lateral_bounce_fp_rate is not None and lateral_bounce_fp_rate >= max_non_dynamic_fp_rate:
        raise ValueError(
            f"ALP-02 VIOLATION: Lateral I/D bounce FP rate {lateral_bounce_fp_rate:.4f} >= {max_non_dynamic_fp_rate}"
        )

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "non_dynamic_precision": non_dynamic_precision,
        "non_dynamic_fp_rate": non_dynamic_fp_rate,
        "static_id_hold_fp_rate": static_id_fp_rate,
        "lateral_bounce_fp_rate": lateral_bounce_fp_rate,
        "subtype_fp_rates": subtype_fp_rates,
        "confusion_matrix": conf_mat,
        "classification_report": report_dict,
    }


def run_training_pipeline(
    features_dir: Path = Path("data/features"),
    models_dir: Path = Path("data/models"),
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Orchestrate loading dynamic partitions, training DynamicJZGRU, evaluating, and saving."""
    models_dir = Path(models_dir)
    features_dir = Path(features_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, classes = load_dynamic_partition(features_dir / "dynamic_train.npz")
    val_x, val_y, _ = load_dynamic_partition(features_dir / "dynamic_val.npz")
    test_x, test_y, _ = load_dynamic_partition(features_dir / "dynamic_test.npz")
    test_tags = _load_optional_sample_tags(features_dir / "dynamic_test.npz")

    print(f"Loaded dynamic trajectory partitions from {features_dir}:")
    print(f"  Train: {train_x.shape[0]} clips ({tuple(train_x.shape[1:])})")
    print(f"  Val:   {val_x.shape[0]} clips")
    print(f"  Test:  {test_x.shape[0]} clips")
    print(f"  Classes ({len(classes)}): {classes}")

    model, train_summary = train_dynamic_model(
        train_features=train_x,
        train_labels=train_y,
        val_features=val_x,
        val_labels=val_y,
        classes=classes,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        seed=seed,
    )

    metrics = evaluate_dynamic_model(
        model=model,
        test_features=test_x,
        test_labels=test_y,
        classes=classes,
        sample_tags=test_tags,
    )

    # Enforce strictly finite parameters prior to serialization (T-03-06)
    for param_name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ValueError(f"Non-finite weight detected in '{param_name}'")

    checkpoint_path = models_dir / "dynamic_jz.pth"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved PyTorch weights to {checkpoint_path}")

    metrics_path = models_dir / "dynamic_jz_metrics.json"
    full_metrics = {
        **train_summary,
        **metrics,
        "classes": classes,
        "sequence_length": DYNAMIC_SEQUENCE_LENGTH,
        "input_dim": DYNAMIC_INPUT_DIM,
        "hidden_dim": model.hidden_dim,
        "num_classes": len(classes),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)
    print(f"Saved evaluation metrics to {metrics_path}")

    return full_metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for DynamicJZGRU training."""
    parser = argparse.ArgumentParser(description="Train DynamicJZGRU on dynamic trajectory data.")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=Path("data/features"),
        help="Directory containing dynamic_{train,val,test}.npz",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("data/models"),
        help="Output directory for dynamic_jz.pth and dynamic_jz_metrics.json",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("--epochs, --batch-size, and --patience must be >= 1")
    if args.lr <= 0:
        parser.error("--lr must be > 0")
    return args


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """CLI entry point for DynamicJZGRU training and evaluation."""
    args = parse_args(argv)
    return run_training_pipeline(
        features_dir=args.features_dir,
        models_dir=args.models_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
