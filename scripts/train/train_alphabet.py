#!/usr/bin/env python3
"""
scripts/train_alphabet.py
PyTorch MLP alphabet classification model training and evaluation.

Trains AlphabetMLP on 128-float normalized landmark representations across 25 classes
(24 static letters + 'nothing'), tracks validation loss with early stopping, evaluates
test partition to assert Macro-F1 >= 0.90 per ALP-01, and serializes checkpoint and metrics.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from asl.models.alphabet_mlp import INPUT_DIM, NUM_CLASSES, AlphabetMLP


def load_dataset_partition(npz_path: Path) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Loads features, labels, and class list from a compressed .npz archive."""
    if not npz_path.exists():
        raise FileNotFoundError(f"Feature archive not found at {npz_path}")

    data = np.load(npz_path, allow_pickle=False)
    features = torch.from_numpy(data["features"]).float()
    labels = torch.from_numpy(data["labels"]).long()
    classes = [str(c) for c in data["classes"]]
    return features, labels, classes


def train_alphabet_model(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    classes: List[str],
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = 42,
) -> Tuple[AlphabetMLP, Dict[str, float]]:
    """
    Trains AlphabetMLP with AdamW optimizer, CrossEntropyLoss, and early stopping.
    Restores the best model weights based on validation loss.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    num_classes = len(classes)
    model = AlphabetMLP(input_dim=INPUT_DIM, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_dataset = TensorDataset(train_features, train_labels)
    val_dataset = TensorDataset(val_features, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None
    best_epoch = 0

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
                raise ValueError(f"Non-finite training loss encountered at epoch {epoch}: {loss.item()}")
            loss.backward()

            # Prevent exploding gradients (T-02-02 mitigation)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            for param_name, param in model.named_parameters():
                if not torch.isfinite(param).all():
                    raise ValueError(f"Non-finite parameter weights detected in '{param_name}' at epoch {epoch}")

            train_loss += loss.item() * batch_x.size(0)
            preds = logits.argmax(dim=-1)
            train_correct += (preds == batch_y).sum().item()

        train_loss /= len(train_dataset)
        train_acc = train_correct / len(train_dataset)

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                v_logits = model(vx)
                v_loss = criterion(v_logits, vy)
                val_loss += v_loss.item() * vx.size(0)
                v_preds = v_logits.argmax(dim=-1)
                val_correct += (v_preds == vy).sum().item()

        val_loss /= len(val_dataset)
        val_acc = val_correct / len(val_dataset)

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
                print(f"Early stopping triggered at epoch {epoch}. Best epoch was {best_epoch} (val_loss={best_val_loss:.4f}).")
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
        model = model.to(device)

    return model, {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
    }


def evaluate_model(
    model: AlphabetMLP,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    classes: List[str],
) -> Dict[str, Any]:
    """
    Evaluates model on unseen test split and calculates macro metrics per ALP-01.
    """
    device = next(model.parameters()).device
    model.eval()

    test_loader = DataLoader(TensorDataset(test_features, test_labels), batch_size=128, shuffle=False)
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            preds = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(by.tolist())

    y_pred = np.array(all_preds)
    y_true = np.array(all_targets)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    macro_precision = float(precision_score(y_true, y_pred, average="macro"))
    macro_recall = float(recall_score(y_true, y_pred, average="macro"))
    accuracy = float((y_pred == y_true).mean())

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=classes,
        output_dict=True,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=classes,
    )

    print("\n--- Test Set Classification Report ---")
    print(report_text)
    print(f"Overall Test Accuracy:        {accuracy * 100:.2f}%")
    print(f"Macro Precision:              {macro_precision:.4f}")
    print(f"Macro Recall:                 {macro_recall:.4f}")
    print(f"Macro F1 Score (ALP-01 >=0.90): {macro_f1:.4f}")

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "classification_report": report_dict,
    }


def run_training_pipeline(
    features_dir: Path,
    models_dir: Path,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = 42,
) -> Dict[str, Any]:
    """Orchestrates loading, training, evaluation, and serialization."""
    models_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, classes = load_dataset_partition(features_dir / "alphabet_train.npz")
    val_x, val_y, _ = load_dataset_partition(features_dir / "alphabet_val.npz")
    test_x, test_y, _ = load_dataset_partition(features_dir / "alphabet_test.npz")

    print(f"Loaded feature partitions from {features_dir}:")
    print(f"  Train: {train_x.shape[0]} samples")
    print(f"  Val:   {val_x.shape[0]} samples")
    print(f"  Test:  {test_x.shape[0]} samples")
    print(f"  Total classes: {len(classes)}")

    model, train_summary = train_alphabet_model(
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

    metrics = evaluate_model(
        model=model,
        test_features=test_x,
        test_labels=test_y,
        classes=classes,
    )

    # ALP-01 Gate: Macro-F1 >= 0.90
    macro_f1 = metrics["macro_f1"]
    if macro_f1 < 0.90:
        raise RuntimeError(
            f"ALP-01 VIOLATION: Macro-F1 is {macro_f1:.4f}, which is below required threshold 0.90"
        )
    print(f"\n[PASSED] ALP-01 Compliance Verified: Macro-F1 {macro_f1:.4f} >= 0.90")

    # Verify all checkpoint weights are strictly finite before saving (T-02-02 mitigation)
    for param_name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise RuntimeError(f"Non-finite weight detected in '{param_name}' prior to serialization")

    # Serialize PyTorch checkpoint
    checkpoint_path = models_dir / "alphabet_mlp.pth"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved PyTorch weights to {checkpoint_path}")

    # Serialize metrics report
    metrics_path = models_dir / "alphabet_mlp_metrics.json"
    full_metrics = {
        **train_summary,
        **metrics,
        "classes": classes,
        "input_dim": INPUT_DIM,
        "num_classes": len(classes),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)
    print(f"Saved evaluation metrics to {metrics_path}")

    return full_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AlphabetMLP on extracted landmark features.")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=Path("data/features"),
        help="Directory containing alphabet_train.npz, alphabet_val.npz, alphabet_test.npz",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("data/models"),
        help="Directory to save checkpoint and metrics",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        features_dir=args.features_dir,
        models_dir=args.models_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
    )
