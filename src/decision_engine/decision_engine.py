
import json
from pathlib import Path
from typing import Any

from src.decision_engine.schemas import EvaluationEvidence
from src.decision_engine.promotion_policy import evaluate_promotion


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "artifacts" / "candidate_evaluation.json"
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "artifacts" / "promotion_decision.json"
)


def load_evaluation_report(
    report_path: str | Path,
) -> dict[str, Any]:

    path = Path(report_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError("Evaluation report must be a JSON object.")

    return report


def validate_evaluation_report(report: dict[str, Any]) -> None:
    required_fields = {
        "model",
        "model_version",
        "predictive_quality",
        "inference_performance",
        "resource_efficiency",
        "measurement_status",
    }

    missing_fields = required_fields - report.keys()

    if missing_fields:
        raise ValueError(
            f"Evaluation report missing fields: {sorted(missing_fields)}"
        )

    if not isinstance(report["measurement_status"], dict):
        raise ValueError("measurement_status must be an object.")


def build_evaluation_evidence(
    report: dict[str, Any],
) -> EvaluationEvidence:

    validate_evaluation_report(report)

    evidence = EvaluationEvidence.from_report(report)
    status = report["measurement_status"]

    # Do not treat an unmeasured category as available evidence.
    if status.get("predictive_quality") != "measured":
        evidence = EvaluationEvidence(
            **{
                **evidence.__dict__,
                "rmse": None,
                "mae": None,
                "nasa_score": None,
                "prediction_bias": None,
            }
        )

    if status.get("inference_performance") != "measured":
        evidence = EvaluationEvidence(
            **{
                **evidence.__dict__,
                "mean_latency_ms": None,
                "p95_latency_ms": None,
                "throughput_requests_per_second": None,
            }
        )

    if status.get("model_size") != "measured":
        evidence = EvaluationEvidence(
            **{
                **evidence.__dict__,
                "model_size_mb": None,
            }
        )

    if status.get("memory_usage") != "measured":
        evidence = EvaluationEvidence(
            **{
                **evidence.__dict__,
                "memory_usage_mb": None,
            }
        )

    if status.get("reliability") != "measured":
        evidence = EvaluationEvidence(
            **{
                **evidence.__dict__,
                "valid_prediction_rate": None,
                "failure_rate": None,
            }
        )

    return evidence


def make_promotion_decision(
    report: dict[str, Any],
):
    evidence = build_evaluation_evidence(report)

    return evaluate_promotion(
        evidence=evidence,
        model_name=report["model"],
        model_version=str(report["model_version"]),
    )


def save_decision(
    decision,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(decision.to_dict(), file, indent=4)

    return path


def run_decision_engine(
    report_path: str | Path = DEFAULT_REPORT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
):
    report = load_evaluation_report(report_path)

    decision = make_promotion_decision(report)

    saved_path = save_decision(decision, output_path)

    print("\n===== AEROGUARD PROMOTION DECISION =====")
    print("Model:", decision.model_name)
    print("Version:", decision.model_version)
    print("Status:", decision.status.value)
    print("Policy:", decision.policy_name)

    print("\nCheck summary:")
    print("Passed:", decision.passed_checks)
    print("Failed:", decision.failed_checks)
    print("Missing:", decision.missing_checks)

    print("\nReasons:")
    for reason in decision.reasons:
        print("-", reason)

    print("\nSaved decision:", saved_path)

    return decision


if __name__ == "__main__":
    run_decision_engine()
