
import json
from pathlib import Path

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DECISION_PATH = PROJECT_ROOT / "artifacts" / "promotion_decision.json"
EVALUATION_PATH = PROJECT_ROOT / "artifacts" / "candidate_evaluation.json"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "AeroGuard-Model-Development"


def main():
    with DECISION_PATH.open("r", encoding="utf-8") as file:
        decision = json.load(file)

    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="Promotion-Decision-Experiment-012"
    ) as run:

        mlflow.set_tags({
            "model_name": decision["model_name"],
            "model_version": decision["model_version"],
            "policy_name": decision["policy_name"],
            "decision_status": decision["status"],
            "decision_type": "automated_eligibility",
            "manual_approval_required": "true",
        })

        mlflow.log_metrics({
            "passed_checks": decision["passed_checks"],
            "failed_checks": decision["failed_checks"],
            "missing_checks": decision["missing_checks"],
            "rmse": evaluation["predictive_quality"]["rmse"],
            "mae": evaluation["predictive_quality"]["mae"],
            "nasa_score": evaluation["predictive_quality"]["nasa_score"],
            "mean_latency_ms": evaluation["inference_performance"]["mean_latency_ms"],
            "p95_latency_ms": evaluation["inference_performance"]["p95_latency_ms"],
            "model_size_mb": evaluation["resource_efficiency"]["model_size_mb"],
            "memory_usage_mb": evaluation["resource_efficiency"]["memory_usage_mb"],
        })

        mlflow.log_artifact(
            str(DECISION_PATH),
            artifact_path="promotion_decisions",
        )

        mlflow.log_artifact(
            str(EVALUATION_PATH),
            artifact_path="evaluation_reports",
        )

        print("Promotion decision logged successfully.")
        print("Decision:", decision["status"])
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()
