
import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = PROJECT_ROOT / "artifacts" / "candidate_evaluation.json"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "AeroGuard-Model-Development"


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(REPORT_PATH)

    with REPORT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="Candidate-Resource-Evaluation-Experiment-011"
    ) as run:

        mlflow.set_tags({
            "model_name": report["model"],
            "model_version": str(report["model_version"]),
            "evaluation_scope": report["evaluation_scope"],
            "benchmark_method": report["inference_method"],
            "evaluation_type": "quality_and_resource",
        })

        mlflow.log_params({
            "dataset": report["dataset"],
            "request_count": report["inference_performance"]["request_count"],
        })

        metrics = {}

        metrics.update(report["predictive_quality"])

        metrics.update({
            "mean_latency_ms":
                report["inference_performance"]["mean_latency_ms"],
            "p95_latency_ms":
                report["inference_performance"]["p95_latency_ms"],
            "throughput_requests_per_second":
                report["inference_performance"][
                    "throughput_requests_per_second"
                ],
            "model_size_mb":
                report["resource_efficiency"]["model_size_mb"],
        })

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(
            str(REPORT_PATH),
            artifact_path="evaluation_reports",
        )

        print("Evaluation report logged successfully.")
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()
