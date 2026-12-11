#!/usr/bin/env python3
"""
scripts/evaluate_baselines.py
Classical ML baseline evaluation (LinearSVC and RandomForestClassifier) on static
alphabet landmark splits (D-11 / EVAL-01) for empirical comparison against AlphabetMLP.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_alphabet_split(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    with np.load(npz_path, allow_pickle=False) as data:
        x = np.asarray(data["features"], dtype=np.float32)
        y = np.asarray(data["labels"], dtype=np.int64)
        classes = [str(c) for c in data["classes"]]
    return x, y, classes


def _score_estimator(
    estimator: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    estimator.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = estimator.predict(x_test)
    predict_seconds = time.perf_counter() - t1

    label_ids = list(range(num_classes))
    return {
        "macro_precision": float(
            precision_score(y_test, y_pred, labels=label_ids, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, y_pred, labels=label_ids, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_test, y_pred, labels=label_ids, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
    }


def evaluate_classical_baselines(
    train_path: Path = _PROJECT_ROOT / "data/features/alphabet_train.npz",
    test_path: Path = _PROJECT_ROOT / "data/features/alphabet_test.npz",
) -> Dict[str, Any]:
    """Train and score LinearSVC and RandomForestClassifier on alphabet splits."""
    x_train, y_train, classes = _load_alphabet_split(Path(train_path))
    x_test, y_test, test_classes = _load_alphabet_split(Path(test_path))
    if classes != test_classes:
        raise ValueError(
            f"Class list mismatch between {train_path} and {test_path}: {classes} != {test_classes}"
        )

    linear_svm = LinearSVC(random_state=42, max_iter=5000)
    random_forest = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)

    svm_metrics = _score_estimator(
        linear_svm, x_train, y_train, x_test, y_test, len(classes)
    )
    rf_metrics = _score_estimator(
        random_forest, x_train, y_train, x_test, y_test, len(classes)
    )

    return {
        "num_train_samples": int(x_train.shape[0]),
        "num_test_samples": int(x_test.shape[0]),
        "num_classes": int(len(classes)),
        "linear_svm": svm_metrics,
        "random_forest": rf_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate classical ML baselines (LinearSVC, RandomForest) on alphabet splits."
    )
    parser.add_argument(
        "--train-npz",
        type=Path,
        default=_PROJECT_ROOT / "data/features/alphabet_train.npz",
        help="Path to alphabet training .npz archive.",
    )
    parser.add_argument(
        "--test-npz",
        type=Path,
        default=_PROJECT_ROOT / "data/features/alphabet_test.npz",
        help="Path to alphabet test .npz archive.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write classical baseline metrics JSON.",
    )
    args = parser.parse_args()

    results = evaluate_classical_baselines(
        train_path=args.train_npz,
        test_path=args.test_npz,
    )

    for name in ("linear_svm", "random_forest"):
        m = results[name]
        print(
            f"[{name}] Macro-P={m['macro_precision']:.4f} Macro-R={m['macro_recall']:.4f} "
            f"Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} | "
            f"fit={m['fit_seconds']:.2f}s predict={m['predict_seconds']:.3f}s"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved baseline metrics to {args.output_json}")


if __name__ == "__main__":
    main()
