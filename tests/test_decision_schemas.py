
from src.decision_engine.schemas import (
    CheckResult,
    CheckStatus,
    DecisionStatus,
    EvaluationEvidence,
    PromotionDecision,
)


def test_evidence_from_evaluation_report():
    report = {
        "predictive_quality": {
            "rmse": 21.4,
            "mae": 15.7,
            "nasa_score": 826.0,
            "prediction_bias": -7.8,
        },
        "inference_performance": {
            "mean_latency_ms": 4.3,
            "p95_latency_ms": 4.6,
            "throughput_requests_per_second": 228.0,
        },
        "resource_efficiency": {
            "model_size_mb": 0.97,
        },
    }

    evidence = EvaluationEvidence.from_report(report)

    assert evidence.rmse == 21.4
    assert evidence.mean_latency_ms == 4.3
    assert evidence.model_size_mb == 0.97
    assert evidence.memory_usage_mb is None


def test_missing_evidence_remains_none():
    evidence = EvaluationEvidence.from_report({})

    assert evidence.rmse is None
    assert evidence.memory_usage_mb is None
    assert evidence.failure_rate is None


def test_decision_counts():
    decision = PromotionDecision(
        model_name="AeroGuard-RUL-XGBoost",
        model_version="1",
        status=DecisionStatus.BLOCKED,
        policy_name="AeroGuard-MultiObjective-v1",
        checks=[
            CheckResult("rmse", CheckStatus.PASSED),
            CheckResult("memory", CheckStatus.MISSING),
            CheckResult("failure_rate", CheckStatus.FAILED),
        ],
    )

    assert decision.passed_checks == 1
    assert decision.missing_checks == 1
    assert decision.failed_checks == 1


def test_decision_serialization():
    decision = PromotionDecision(
        model_name="AeroGuard-RUL-XGBoost",
        model_version="1",
        status=DecisionStatus.BLOCKED,
        policy_name="AeroGuard-MultiObjective-v1",
        reasons=["Memory usage has not been measured."],
    )

    result = decision.to_dict()

    assert result["status"] == "blocked"
    assert result["policy_name"] == "AeroGuard-MultiObjective-v1"
    assert len(result["reasons"]) == 1
