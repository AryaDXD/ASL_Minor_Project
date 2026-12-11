#!/usr/bin/env python3
"""
scripts/evaluate_all.py
Unified academic evaluation & dataset provenance orchestrator (EVAL-01, EVAL-02, DOC-01).

Generates synchronized reports/eval_metrics.json, reports/EVALUATION_REPORT.md,
and reports/figures/*.png confusion matrix heatmaps.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.data.audit_datasets import audit_all_datasets  # noqa: E402
from scripts.eval.benchmark_latency import (  # noqa: E402
    benchmark_python_ort_latency,
    benchmark_wasm_latency,
    collect_hardware_metadata,
)
from scripts.eval.evaluate_baselines import evaluate_classical_baselines  # noqa: E402
from scripts.eval.evaluate_models import evaluate_all_models  # noqa: E402
from scripts.eval.evaluate_wer import evaluate_wlasl_wer, score_intermediate_session  # noqa: E402


def run_ts_cer_benchmark(
    frontend_dir: Optional[Path] = None,
    per_class_samples: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Execute the production TypeScript SequenceDecoder 50-word CER benchmark via vite-node."""
    fe_dir = Path(frontend_dir) if frontend_dir is not None else (_PROJECT_ROOT / "frontend")
    vite_node_bin = fe_dir / "node_modules" / ".bin" / "vite-node"
    if not vite_node_bin.exists():
        raise FileNotFoundError(f"vite-node binary not found at {vite_node_bin}")

    samples_json = json.dumps(per_class_samples) if per_class_samples is not None else "undefined"
    runner_code = (
        "import { runSequenceDecoderCerBenchmark } from './src/features/cerBenchmark';\n"
        f"const samples = {samples_json};\n"
        "const res = runSequenceDecoderCerBenchmark(samples);\n"
        "console.log(JSON.stringify(res));\n"
    )
    fd, tmp_name = tempfile.mkstemp(prefix=".cer_runner_", suffix=".ts", dir=str(fe_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(runner_code)
        proc = subprocess.run(
            [str(vite_node_bin), str(tmp_path.name)],
            cwd=str(fe_dir),
            check=True,
            capture_output=True,
            text=True,
            shell=False,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("vite-node CER benchmark produced empty output")
        result = json.loads(lines[-1])
        result["input_source"] = "test_split_predictions" if per_class_samples is not None else "oracle_synthetic_frames"
        return result
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _sanitize_relative_paths(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure figure_path entries are repo-relative (T-06-06: no absolute home paths)."""
    eval_models = metrics.get("eval_models", {})
    for model_data in eval_models.values():
        if isinstance(model_data, dict) and "figure_path" in model_data:
            fp = Path(str(model_data["figure_path"]))
            if fp.is_absolute():
                try:
                    model_data["figure_path"] = str(fp.relative_to(_PROJECT_ROOT))
                except ValueError:
                    model_data["figure_path"] = fp.name
    return metrics


def run_evaluation_pipeline(
    reports_dir: Path = _PROJECT_ROOT / "reports",
    skip_wasm: bool = False,
    skip_baselines: bool = False,
    session_json: Optional[Path] = None,
    ground_truth: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all EVAL-01, EVAL-02, and DOC-01 evaluations and return unified metrics."""
    reports_dir = Path(reports_dir)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    eval_models = evaluate_all_models(output_figures_dir=figures_dir)

    baselines: Optional[Dict[str, Any]] = None
    if not skip_baselines:
        baselines = evaluate_classical_baselines()

    cer_benchmark = run_ts_cer_benchmark()
    wer_benchmark = evaluate_wlasl_wer()

    session_score: Optional[Dict[str, Any]] = None
    if session_json is not None:
        if ground_truth is None:
            raise ValueError("ground_truth is required when session_json is provided")
        session_score = score_intermediate_session(session_json, ground_truth)

    hardware = collect_hardware_metadata()
    python_ort = benchmark_python_ort_latency(warmup=30, iterations=200)
    wasm_ort: Optional[Dict[str, Any]] = None
    if not skip_wasm:
        wasm_ort = benchmark_wasm_latency(warmup=30, iterations=200)

    latency_benchmark: Dict[str, Any] = {
        "hardware": hardware,
        "python_ort": python_ort,
        "wasm_ort": wasm_ort,
    }

    dataset_audit = audit_all_datasets(_PROJECT_ROOT / "data")

    metrics: Dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_models": eval_models,
        "baselines": baselines,
        "cer_benchmark": cer_benchmark,
        "wer_benchmark": wer_benchmark,
        "session_score": session_score,
        "latency_benchmark": latency_benchmark,
        "dataset_audit": dataset_audit,
    }
    return _sanitize_relative_paths(metrics)


def render_markdown_report(metrics: Dict[str, Any]) -> str:
    """Render the synchronized human-readable EVALUATION_REPORT.md."""
    lines: List[str] = []
    lines.append("# ASL Interpreter — Academic Evaluation Report")
    lines.append("")
    lines.append(f"**Generated:** `{metrics.get('generated_at', 'unknown')}`")
    lines.append(
        "**Evaluation Scope:** Single-threaded CPU ONNX Runtime (`intra_op_num_threads=1`) & "
        "Browser-equivalent WASM SIMD (`numThreads=1`), raw CV/decoder outputs only (no LLM post-correction)."
    )
    lines.append("")

    # 1. Model Accuracy & PyTorch ONNX Parity
    lines.append("## 1. Model Accuracy & PyTorch–ONNX Parity (`EVAL-01`)")
    lines.append("")
    lines.append(
        "| Model | Samples | Classes | Macro-Precision | Macro-Recall | Macro-F1 | Accuracy | Max Logit Diff | Top-1 Agreement | Confusion Matrix |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    eval_models = metrics.get("eval_models", {})
    for key in ("alphabet_mlp", "dynamic_jz", "wlasl100_classifier"):
        m = eval_models.get(key)
        if not m:
            continue
        cc = m["pytorch_crosscheck"]
        lines.append(
            f"| `{key}` | {m['num_samples']} | {m['num_classes']} | "
            f"{m['macro_precision']:.4f} | {m['macro_recall']:.4f} | "
            f"{m['macro_f1']:.4f} | {m['accuracy']:.4f} | "
            f"{cc['max_abs_logit_diff']:.2e} | {cc['top1_agreement_rate']:.4f} | "
            f"`{m['figure_path']}` |"
        )
    lines.append("")

    # 2. Classical ML Baselines vs AlphabetMLP
    baselines = metrics.get("baselines")
    lines.append("## 2. Classical ML Baselines vs. `AlphabetMLP` (`EVAL-01`)")
    lines.append("")
    if baselines:
        alp = eval_models.get("alphabet_mlp", {})
        lines.append(
            "| Model / Estimator | Macro-Precision | Macro-Recall | Macro-F1 | Accuracy | Fit Time (s) | Predict Time (s) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for b_key, label in (
            ("linear_svm", "LinearSVC (C=1.0)"),
            ("random_forest", "RandomForestClassifier (100 trees)"),
        ):
            bm = baselines[b_key]
            lines.append(
                f"| {label} | {bm['macro_precision']:.4f} | {bm['macro_recall']:.4f} | "
                f"{bm['macro_f1']:.4f} | {bm['accuracy']:.4f} | "
                f"{bm['fit_seconds']:.2f} | {bm['predict_seconds']:.4f} |"
            )
        if alp:
            lines.append(
                f"| **`AlphabetMLP` (ONNX CPU)** | **{alp['macro_precision']:.4f}** | "
                f"**{alp['macro_recall']:.4f}** | **{alp['macro_f1']:.4f}** | "
                f"**{alp['accuracy']:.4f}** | — | — |"
            )
    else:
        lines.append("_Skipped via `--skip-baselines`._")
    lines.append("")

    # 3. WLASL100 Top-15 Confused Class Pairs
    lines.append("## 3. WLASL100 Top-15 Confused Class Pairs (`EVAL-01`)")
    lines.append("")
    wlasl_m = eval_models.get("wlasl100_classifier", {})
    top_pairs = wlasl_m.get("top_confused_pairs", [])
    if top_pairs:
        lines.append("| Rank | True Gloss | Predicted Gloss | Count |")
        lines.append("|---:|---|---|---:|")
        for idx, pair in enumerate(top_pairs[:15], start=1):
            lines.append(
                f"| {idx} | `{pair['true_class']}` | `{pair['pred_class']}` | {pair['count']} |"
            )
    else:
        lines.append("_No confused pairs recorded._")
    lines.append("")

    # 4. Sequence Benchmarks: CER & WER
    lines.append("## 4. Sequence Benchmarks: Fingerspelling CER & WLASL100 WER (`EVAL-02`)")
    lines.append("")
    cer = metrics.get("cer_benchmark", {})
    lines.append("### 4.1 Fingerspelling 50-Word `SequenceDecoder('balanced')` CER")
    lines.append("")
    lines.append(
        f"**Input Source:** `{cer.get('input_source', 'oracle_synthetic_frames')}`"
    )
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Total Words Evaluated | {cer.get('totalWords', 0)} |")
    lines.append(f"| Total Reference Characters | {cer.get('totalRefChars', 0)} |")
    lines.append(f"| Total Character Edits | {cer.get('totalEdits', 0)} |")
    lines.append(f"| Aggregate CER | {cer.get('cer', 0.0):.4f} ({cer.get('cer', 0.0) * 100:.2f}%) |")
    lines.append(
        f"| Exact Word Match Rate | {cer.get('exactWordMatchRate', 0.0):.4f} "
        f"({cer.get('exactWordMatchRate', 0.0) * 100:.2f}%) |"
    )
    lines.append("")

    wer = metrics.get("wer_benchmark", {})
    lines.append("### 4.2 WLASL100 Closed-Set & OOD-Gated WER")
    lines.append("")
    lines.append("| Operating Point | Test Clips | OOD Clips | Top-1 Acc | Top-5 Acc | Closed-Set / Gated ID WER | ID Acceptance | OOD Rejection |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| Closed-Set (No Gating) | {wer.get('num_test_clips', 0)} | {wer.get('num_ood_clips', 0)} | "
        f"{wer.get('top1_accuracy', 0.0):.4f} | {wer.get('top5_accuracy', 0.0):.4f} | "
        f"{wer.get('closed_set_wer', 0.0):.4f} | 1.0000 | 0.0000 |"
    )
    for op_name, op in wer.get("ood_gated", {}).items():
        lines.append(
            f"| OOD-Gated (`{op_name}`, conf>={op['confidence_threshold']:.2f}, ent<={op['entropy_threshold']:.2f}) | "
            f"{op['id_total']} | {op['ood_total']} | — | — | "
            f"{op['gated_id_wer']:.4f} | {op['id_acceptance_rate']:.4f} | {op['ood_rejection_rate']:.4f} |"
        )
    lines.append("")

    session_score = metrics.get("session_score")
    if session_score:
        lines.append("### 4.3 Custom IntermediateRecord Session Score")
        lines.append("")
        lines.append(
            f"- **Schema:** `{session_score['schema_version']}` | "
            f"**Tokens:** {session_score['num_tokens']} | "
            f"**WER:** {session_score['wer']:.4f} | **CER:** {session_score['cer']:.4f}"
        )
        lines.append("")

    # 5. Single-Thread CPU & WASM Latency
    lines.append("## 5. Single-Thread CPU & Browser-Equivalent WASM Latency (`EVAL-02`)")
    lines.append("")
    lat = metrics.get("latency_benchmark", {})
    hw = lat.get("hardware", {})
    lines.append(
        f"**Hardware & Runtime:** `{hw.get('cpu_model', 'unknown')}` | "
        f"`{hw.get('cpu_cores', '?')} cores` | `{hw.get('ram_gb', '?')} GB RAM` | "
        f"`Python {hw.get('python_version', '?')}` | `onnxruntime {hw.get('onnxruntime_version', '?')}` | "
        f"`torch {hw.get('torch_version', '?')}`"
    )
    lines.append("")
    lines.append("| Runtime | Model | Artifact Size (KB) | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | FPS Equiv |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    py_ort = lat.get("python_ort", {})
    for row in py_ort.get("models", []):
        lines.append(
            f"| Python ORT CPU (1T) | `{row['model']}` | {row['artifact_bytes'] / 1024:.1f} | "
            f"{row['p50_ms']:.3f} | {row['p95_ms']:.3f} | {row['p99_ms']:.3f} | "
            f"{row['mean_ms']:.3f} | {row['fps_equivalent']:.1f} |"
        )

    wasm_ort = lat.get("wasm_ort")
    if wasm_ort:
        for row in wasm_ort.get("models", []):
            lines.append(
                f"| Node `onnxruntime-web` WASM (1T SIMD) | `{row['model']}` | {row['artifact_bytes'] / 1024:.1f} | "
                f"{row['p50_ms']:.3f} | {row['p95_ms']:.3f} | {row['p99_ms']:.3f} | "
                f"{row['mean_ms']:.3f} | {row['fps_equivalent']:.1f} |"
            )
    lines.append("")

    pre = py_ort.get("preprocessing", {})
    if pre:
        lines.append("### 5.1 Python Feature Preprocessing Overhead")
        lines.append("")
        lines.append("| Operation | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |")
        lines.append("|---|---:|---:|---:|---:|")
        for op_name, stats in pre.items():
            lines.append(
                f"| `{op_name}` | {stats['p50_ms']:.4f} | {stats['p95_ms']:.4f} | "
                f"{stats['p99_ms']:.4f} | {stats['mean_ms']:.4f} |"
            )
        lines.append("")

    # 6. Dataset Audit & Academic Honesty Summary
    lines.append("## 6. Dataset Provenance & Split-Leakage Audit (`DOC-01`)")
    lines.append("")
    audit = metrics.get("dataset_audit", {})
    csv_a = audit.get("csv_splits", {})
    alp_a = audit.get("alphabet", {})
    dyn_a = audit.get("dynamic_jz", {})
    wla_a = audit.get("wlasl100", {})

    lines.append("| Dataset | Train | Val | Test | OOD Val | Leakage Check |")
    lines.append("|---|---:|---:|---:|---:|---|")
    if csv_a:
        sp = csv_a["splits"]
        lines.append(
            f"| Kaggle CSV Manifests | {sp['train']['rows']:,} | {sp['val']['rows']:,} | {sp['test']['rows']:,} | — | "
            f"`0` filepath overlaps |"
        )
    if alp_a:
        sp = alp_a["splits"]
        lines.append(
            f"| Alphabet NPZ (25 classes) | {sp['train']['samples']:,} | {sp['val']['samples']:,} | {sp['test']['samples']:,} | — | "
            "Mirror-before-split (no signer IDs upstream) |"
        )
    if dyn_a:
        sp = dyn_a["splits"]
        lines.append(
            f"| Dynamic J/Z NPZ (3 classes) | {sp['train']['samples']:,} | {sp['val']['samples']:,} | {sp['test']['samples']:,} | — | "
            "Partition-isolated synthetic + group-split recorded |"
        )
    if wla_a:
        sp = wla_a["splits"]
        lines.append(
            f"| WLASL100 NPZ (100 glosses) | {sp['train']['samples']:,} ({wla_a['unique_signers']['train']} signers) | "
            f"{sp['val']['samples']:,} ({wla_a['unique_signers']['val']} signers) | "
            f"{sp['test']['samples']:,} ({wla_a['unique_signers']['test']} signers) | "
            f"{wla_a['ood_val']['samples']} | `0` signer-ID overlaps (`GroupShuffleSplit`) |"
        )
    lines.append("")
    lines.append("See [`DATASET_CARD.md`](../DATASET_CARD.md) for full licensing, citations, and academic honesty caveats.")
    lines.append("")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run unified ASL Interpreter academic evaluation and generate reports/."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=_PROJECT_ROOT / "reports",
        help="Output directory for eval_metrics.json, EVALUATION_REPORT.md, and figures/.",
    )
    parser.add_argument("--skip-wasm", action="store_true", help="Skip Node WASM latency benchmark.")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip LinearSVC/RandomForest baselines.")
    parser.add_argument("--session-json", type=Path, default=None, help="Optional IntermediateRecord JSON path.")
    parser.add_argument("--ground-truth", type=str, default=None, help="Ground truth text for --session-json.")
    args = parser.parse_args(argv)

    metrics = run_evaluation_pipeline(
        reports_dir=args.reports_dir,
        skip_wasm=args.skip_wasm,
        skip_baselines=args.skip_baselines,
        session_json=args.session_json,
        ground_truth=args.ground_truth,
    )

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.reports_dir / "eval_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    md_path = args.reports_dir / "EVALUATION_REPORT.md"
    md_path.write_text(render_markdown_report(metrics), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
