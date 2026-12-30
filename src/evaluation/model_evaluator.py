
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from src.evaluation.metrics import calculate_regression_metrics


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inference_times_ms: np.ndarray,
    model_path: str | Path,
) -> dict[str, Any]:
    """
    Evaluate predictive quality, inference performance,
    and model storage size.

    All inference times must be measured in milliseconds.
    """

    # 1. Validate inference measurements
    inference_times = np.asarray(inference_times_ms, dtype=float)

    if inference_times.ndim != 1:
        raise ValueError("Inference times must be one-dimensional.")

    if inference_times.size == 0:
        raise ValueError("Inference times cannot be empty.")

    if not np.isfinite(inference_times).all():
        raise ValueError("Inference times contain non-finite values.")

    if (inference_times < 0).any():
        raise ValueError("Inference times cannot be negative.")

    # 2. Calculate predictive quality
    regression_metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    # 3. Calculate inference performance
    total_inference_time_ms = float(np.sum(inference_times))
    mean_latency_ms = float(np.mean(inference_times))
    p95_latency_ms = float(np.percentile(inference_times, 95))

    total_requests = inference_times.size

    if total_inference_time_ms > 0:
        throughput = total_requests / (total_inference_time_ms / 1000)
    else:
        throughput = None

    # 4. Calculate model storage size
    model_file = Path(model_path)

    if not model_file.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_file}"
        )

    if not model_file.is_file():
        raise ValueError("Model path must point to a file.")

    model_size_mb = model_file.stat().st_size / (1024 ** 2)

    # 5. Construct evaluation report
    return {
        "predictive_quality": regression_metrics,
        "inference_performance": {
            "request_count": int(total_requests),
            "total_inference_time_ms": total_inference_time_ms,
            "mean_latency_ms": mean_latency_ms,
            "p95_latency_ms": p95_latency_ms,
            "throughput_requests_per_second": (
                float(throughput) if throughput is not None else None
            ),
        },
        "resource_efficiency": {
            "model_size_mb": float(model_size_mb),
        },
        "measurement_status": {
            "predictive_quality": "measured",
            "inference_performance": "measured",
            "model_size": "measured",
            "memory_usage": "not_measured",
            "reliability": "not_measured",
        },
    }
