
import json

from src.decision_engine.decision_engine import (
    build_evaluation_evidence,
    load_evaluation_report,
    make_promotion_decision,
    save_decision,
)
from src.decision_engine.schemas import DecisionStatus


def candidate_report():
    return {
        "model": "AeroGuard-RUL-XGBoost",
        "model_version": 1,
        "predictive_quality": {
            "rmse": 21.426492,
            "mae": 15.700269,
            "nasa_score": 826.071172,
            "prediction_bias": -7.882425,
        },
        "inference_performance": {
            "mean_latency_ms": 4.367723,
            "p95_latency_ms": 4.61841,
            "throughput_requests_per_second": 228.9522,
        },
        "resource_efficiency": {
            "model_size_mb": 0.972528,
        },
        "measurement_status": {
            "predictive_quality": "measured",
            "inference_performance": "measured",
            "model_size": "measured",
            "memory_usage": "not_measured",
            "reliability": "not_measured",
        },
    }


def test_unmeasured_evidence_is_removed():
    evidence = build_evaluation_evidence(candidate_report())

    assert evidence.rmse == 21.426492
    assert evidence.model_size_mb == 0.972528
    assert evidence.memory_usage_mb is None
    assert evidence.valid_prediction_rate is None
    assert evidence.failure_rate is None


def test_real_candidate_is_blocked():
    decision = make_promotion_decision(candidate_report())

    assert decision.status == DecisionStatus.BLOCKED
    assert decision.passed_checks == 8
    assert decision.failed_checks == 0
    assert decision.missing_checks == 3


def test_decision_is_saved(tmp_path):
    decision = make_promotion_decision(candidate_report())

    output_path = tmp_path / "decision.json"

    saved_path = save_decision(decision, output_path)

    assert saved_path.exists()

    with saved_path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    assert result["status"] == "blocked"
    assert result["model_version"] == "1"


def test_report_loading(tmp_path):
    report_path = tmp_path / "report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(candidate_report(), file)

    report = load_evaluation_report(report_path)

    assert report["model"] == "AeroGuard-RUL-XGBoost"
