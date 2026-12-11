"""WLASL100 closed-set/OOD-gated WER evaluator and IntermediateRecord session scorer."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.schemas import IntermediateRecord  # noqa: E402

PROB_EPSILON = 1e-12
DEFAULT_WLASL_ONNX = REPO_ROOT / "frontend" / "public" / "models" / "wlasl100_classifier.onnx"
DEFAULT_WLASL_TEST = REPO_ROOT / "data" / "features" / "wlasl100" / "test.npz"
DEFAULT_WLASL_OOD = REPO_ROOT / "data" / "features" / "wlasl100" / "ood_val.npz"

OOD_OPERATING_POINTS: dict[str, tuple[float, float]] = {
    "calibrated": (0.35, 0.65),
    "production_default": (0.55, 0.55),
}


def compute_edit_distance(ref_seq: list[str], hyp_seq: list[str]) -> int:
    """Compute Levenshtein edit distance between two token/character sequences."""
    m, n = len(ref_seq), len(hyp_seq)
    if m == 0:
        return n
    if n == 0:
        return m

    prev = list(range(n + 1))
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i
        ref_item = ref_seq[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ref_item == hyp_seq[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev, curr = curr, prev

    return prev[n]


def compute_normalized_entropy(probs: np.ndarray) -> float:
    """Compute normalized Shannon entropy H(p) / log(K) in [0, 1]."""
    arr = np.asarray(probs, dtype=np.float64).ravel()
    num_classes = arr.shape[0]
    if num_classes <= 1:
        return 0.0

    max_entropy = math.log(num_classes)
    if max_entropy <= 0.0:
        return 0.0

    entropy = 0.0
    for p in arr:
        if math.isfinite(p) and p > PROB_EPSILON:
            entropy -= float(p) * math.log(float(p))

    normalized = entropy / max_entropy
    if not math.isfinite(normalized) or normalized <= 0.0:
        return 0.0
    return 1.0 if normalized >= 1.0 else float(normalized)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _create_single_thread_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def evaluate_wlasl_wer(
    model_path: Path = DEFAULT_WLASL_ONNX,
    test_npz_path: Path = DEFAULT_WLASL_TEST,
    ood_npz_path: Path = DEFAULT_WLASL_OOD,
) -> dict[str, Any]:
    """Evaluate closed-set 100-class WER and OOD-gated WER at calibrated & production thresholds."""
    test_data = np.load(test_npz_path, allow_pickle=False)
    test_features = np.asarray(test_data["features"], dtype=np.float32)
    test_labels = np.asarray(test_data["labels"], dtype=np.int64)

    ood_data = np.load(ood_npz_path, allow_pickle=False)
    ood_features = np.asarray(ood_data["features"], dtype=np.float32)

    session = _create_single_thread_session(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    id_probs: list[np.ndarray] = []
    id_top1_preds: list[int] = []
    top5_hits = 0

    for i in range(test_features.shape[0]):
        clip = test_features[i : i + 1]
        logits = session.run([output_name], {input_name: clip})[0][0]
        probs = _softmax(logits)
        id_probs.append(probs)

        top5 = np.argsort(probs)[-5:][::-1]
        top1 = int(top5[0])
        id_top1_preds.append(top1)
        if int(test_labels[i]) in top5:
            top5_hits += 1

    ood_probs: list[np.ndarray] = []
    for i in range(ood_features.shape[0]):
        clip = ood_features[i : i + 1]
        logits = session.run([output_name], {input_name: clip})[0][0]
        ood_probs.append(_softmax(logits))

    num_test = int(test_features.shape[0])
    num_ood = int(ood_features.shape[0])

    correct_top1 = sum(
        1 for pred, true_lbl in zip(id_top1_preds, test_labels) if pred == int(true_lbl)
    )
    top1_acc = correct_top1 / num_test if num_test > 0 else 0.0
    top5_acc = top5_hits / num_test if num_test > 0 else 0.0
    closed_set_wer = 1.0 - top1_acc

    ood_gated: dict[str, dict[str, Any]] = {}
    for point_name, (conf_thresh, ent_thresh) in OOD_OPERATING_POINTS.items():
        id_accepted = 0
        id_accepted_correct = 0
        for probs, pred, true_lbl in zip(id_probs, id_top1_preds, test_labels):
            top1_prob = float(np.max(probs))
            norm_ent = compute_normalized_entropy(probs)
            if top1_prob >= conf_thresh and norm_ent <= ent_thresh:
                id_accepted += 1
                if pred == int(true_lbl):
                    id_accepted_correct += 1

        ood_rejected = 0
        for probs in ood_probs:
            top1_prob = float(np.max(probs))
            norm_ent = compute_normalized_entropy(probs)
            if top1_prob < conf_thresh or norm_ent > ent_thresh:
                ood_rejected += 1

        id_acceptance_rate = id_accepted / num_test if num_test > 0 else 0.0
        gated_id_wer = (
            1.0 - (id_accepted_correct / id_accepted) if id_accepted > 0 else 1.0
        )
        ood_rejection_rate = ood_rejected / num_ood if num_ood > 0 else 0.0

        ood_gated[point_name] = {
            "confidence_threshold": conf_thresh,
            "entropy_threshold": ent_thresh,
            "id_accepted": id_accepted,
            "id_total": num_test,
            "id_acceptance_rate": id_acceptance_rate,
            "gated_id_wer": gated_id_wer,
            "ood_rejected": ood_rejected,
            "ood_total": num_ood,
            "ood_rejection_rate": ood_rejection_rate,
        }

    return {
        "num_test_clips": num_test,
        "num_ood_clips": num_ood,
        "top1_accuracy": top1_acc,
        "top5_accuracy": top5_acc,
        "closed_set_wer": closed_set_wer,
        "ood_gated": ood_gated,
    }


def score_intermediate_session(
    session_json_path: Path,
    ground_truth: str,
) -> dict[str, Any]:
    """Validate IntermediateRecord v1.0 JSON and score raw token.value WER/CER only."""
    raw_text = Path(session_json_path).read_text(encoding="utf-8")
    record = IntermediateRecord.model_validate_json(raw_text)

    raw_tokens = [tok.value for tok in record.tokens]
    hyp_tokens = [tok.strip().upper() for tok in raw_tokens if tok.strip()]
    ref_tokens = [w.strip().upper() for w in ground_truth.strip().split() if w.strip()]

    word_edits = compute_edit_distance(ref_tokens, hyp_tokens)
    wer = (
        word_edits / len(ref_tokens)
        if ref_tokens
        else (0.0 if not hyp_tokens else 1.0)
    )

    ref_chars = list(" ".join(ref_tokens))
    hyp_chars = list(" ".join(hyp_tokens))
    char_edits = compute_edit_distance(ref_chars, hyp_chars)
    cer = (
        char_edits / len(ref_chars)
        if ref_chars
        else (0.0 if not hyp_chars else 1.0)
    )

    return {
        "schema_version": record.schema_version,
        "num_tokens": len(record.tokens),
        "raw_tokens": raw_tokens,
        "ground_truth": ground_truth,
        "wer": wer,
        "cer": cer,
        "word_edits": word_edits,
        "ref_words": len(ref_tokens),
        "char_edits": char_edits,
        "ref_chars": len(ref_chars),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate WLASL100 closed-set/OOD-gated WER or score IntermediateRecord JSON."
    )
    parser.add_argument("--session-json", type=Path, default=None, help="Optional IntermediateRecord JSON path")
    parser.add_argument("--ground-truth", type=str, default=None, help="Ground-truth transcript for --session-json")
    args = parser.parse_args(argv)

    result: dict[str, Any] = {
        "wlasl100_wer": evaluate_wlasl_wer(),
    }

    if args.session_json is not None:
        if args.ground_truth is None:
            parser.error("--ground-truth is required when --session-json is provided")
        result["session_score"] = score_intermediate_session(args.session_json, args.ground_truth)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
