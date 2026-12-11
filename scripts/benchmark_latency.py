"""Single-thread Python ORT CPU and Node onnxruntime-web WASM latency benchmark."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asl.features import (  # noqa: E402
    build_trajectory_tensor,
    normalize_frame,
    resample_clip_to_fixed_length,
)

MODELS_DIR = REPO_ROOT / "frontend" / "public" / "models"
WASM_BENCH_SCRIPT = REPO_ROOT / "frontend" / "scripts" / "benchmark_wasm.mjs"

MODEL_SPECS: list[tuple[str, str, tuple[int, ...]]] = [
    ("alphabet_mlp", "alphabet_mlp.onnx", (1, 128)),
    ("dynamic_jz", "dynamic_jz.onnx", (1, 24, 140)),
    ("wlasl100_classifier", "wlasl100_classifier.onnx", (1, 32, 140)),
]


def collect_hardware_metadata() -> dict[str, Any]:
    """Collect CPU model, core count, RAM, and ML runtime versions."""
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                if val.strip():
                    cpu_model = val.strip()
                break

    ram_gb = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_gb = round(int(parts[1]) / (1024 * 1024), 2)
                break

    return {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "torch_version": torch.__version__,
    }


def _summarize_timings(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(mean_ms, 4),
        "fps_equivalent": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _time_callable(fn: Callable[[], Any], warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return _summarize_timings(times_ms)


def benchmark_python_ort_latency(
    warmup: int = 30,
    iterations: int = 200,
) -> dict[str, Any]:
    """Measure single-thread ORT CPU latency across all 3 models and feature preprocessing."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1

    models_out: list[dict[str, Any]] = []
    for name, filename, shape in MODEL_SPECS:
        model_path = MODELS_DIR / filename
        artifact_bytes = model_path.stat().st_size
        session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        dummy = np.linspace(-0.4, 0.4, int(np.prod(shape)), dtype=np.float32).reshape(shape)

        stats = _time_callable(
            lambda s=session, on=output_name, in_n=input_name, x=dummy: s.run([on], {in_n: x}),
            warmup=warmup,
            iterations=iterations,
        )
        models_out.append(
            {
                "model": name,
                "file": filename,
                "artifact_bytes": artifact_bytes,
                "input_shape": list(shape),
                "warmup": warmup,
                "iterations": iterations,
                **stats,
            }
        )

    # Preprocessing overhead benchmarks
    sample_landmarks = [
        {"x": 0.5 + 0.01 * i, "y": 0.5 - 0.01 * i, "z": 0.01 * (i % 3)}
        for i in range(21)
    ]
    sample_hands = [{"handedness": "Right", "score": 0.99, "landmarks": sample_landmarks}]

    rng = np.random.default_rng(42)
    frames_24 = rng.normal(0.0, 0.2, size=(24, 128)).astype(np.float32)
    anchors_24 = rng.normal(0.0, 0.2, size=(24, 8)).astype(np.float32)
    anchors_24[:, 7] = 1.0

    frames_45 = rng.normal(0.0, 0.2, size=(45, 128)).astype(np.float32)
    anchors_45 = rng.normal(0.0, 0.2, size=(45, 8)).astype(np.float32)
    anchors_45[:, 7] = 1.0

    preprocessing = {
        "normalize_frame": _time_callable(
            lambda: normalize_frame(sample_hands),
            warmup=warmup,
            iterations=iterations,
        ),
        "build_trajectory_tensor": _time_callable(
            lambda: build_trajectory_tensor(frames_24, anchors_24),
            warmup=warmup,
            iterations=iterations,
        ),
        "resample_clip_to_fixed_length": _time_callable(
            lambda: resample_clip_to_fixed_length(frames_45, anchors_45, target_length=32),
            warmup=warmup,
            iterations=iterations,
        ),
    }

    return {
        "runtime": "python-onnxruntime-cpu",
        "ort_threads": {"intra_op_num_threads": 1, "inter_op_num_threads": 1},
        "models": models_out,
        "preprocessing": preprocessing,
    }


def benchmark_wasm_latency(warmup: int = 30, iterations: int = 200) -> dict[str, Any]:
    """Invoke Node onnxruntime-web WASM CPU (numThreads=1, simd=true) benchmark."""
    proc = subprocess.run(
        [
            "node",
            str(WASM_BENCH_SCRIPT),
            "--warmup",
            str(warmup),
            "--iterations",
            str(iterations),
        ],
        check=True,
        capture_output=True,
        text=True,
        shell=False,
    )
    return json.loads(proc.stdout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark single-thread Python ORT CPU and Node WASM CPU latency."
    )
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--skip-wasm", action="store_true")
    args = parser.parse_args(argv)

    result: dict[str, Any] = {
        "hardware": collect_hardware_metadata(),
        "python_ort": benchmark_python_ort_latency(
            warmup=args.warmup,
            iterations=args.iterations,
        ),
    }
    if not args.skip_wasm:
        result["wasm_ort"] = benchmark_wasm_latency(
            warmup=args.warmup,
            iterations=args.iterations,
        )

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
