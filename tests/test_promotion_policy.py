
from src.decision_engine.schemas import (
    DecisionStatus,
    EvaluationEvidence,
)
from src.decision_engine.promotion_policy import (
    evaluate_promotion,
    evaluate_metric,
    load_promotion_config,
    validate_policy,
)
from src.decision_engine.schemas import CheckStatus


def test_policy_configuration_loads():
    policy = load_promotion_config()

    validate_policy(policy)

    assert policy["policy_name"] == "AeroGuard-MultiObjective-v1"


def test_metric_passes_max_threshold():
    result = evaluate_metric(
        "rmse",
        20.0,
        {"operator": "max", "value": 25.0},
    )

    assert result.status == CheckStatus.PASSED


def test_metric_fails_max_threshold():
    result = evaluate_metric(
        "rmse",
        30.0,
        {"operator": "max", "value": 25.0},
    )

    assert result.status == CheckStatus.FAILED


def test_metric_handles_absolute_bias():
    result = evaluate_metric(
        "prediction_bias",
        -8.0,
        {"operator": "absolute_max", "value": 10.0},
    )

    assert result.status == CheckStatus.PASSED


def test_missing_metric_is_not_passed():
    result = evaluate_metric(
        "memory_usage_mb",
        None,
        {"operator": "max", "value": 512.0},
    )

    assert result.status == CheckStatus.MISSING


def test_candidate_is_blocked_when_evidence_is_missing():
    evidence = EvaluationEvidence(
        rmse=21.4,
        mae=15.7,
        nasa_score=826.0,
        prediction_bias=-7.8,
        mean_latency_ms=4.3,
        p95_latency_ms=4.6,
        throughput_requests_per_second=228.0,
        model_size_mb=0.97,
    )

    decision = evaluate_promotion(
        evidence,
        model_name="AeroGuard-RUL-XGBoost",
        model_version="1",
    )

    assert decision.status == DecisionStatus.BLOCKED
    assert decision.missing_checks == 3


def test_candidate_approved_when_all_evidence_passes():
    evidence = EvaluationEvidence(
        rmse=21.4,
        mae=15.7,
        nasa_score=826.0,
        prediction_bias=-7.8,
        mean_latency_ms=4.3,
        p95_latency_ms=4.6,
        throughput_requests_per_second=228.0,
        model_size_mb=0.97,
        memory_usage_mb=100.0,
        valid_prediction_rate=1.0,
        failure_rate=0.0,
    )

    decision = evaluate_promotion(
        evidence,
        model_name="AeroGuard-RUL-XGBoost",
        model_version="1",
    )

    assert decision.status == DecisionStatus.APPROVED
    assert decision.missing_checks == 0
    assert decision.failed_checks == 0
    assert decision.passed_checks == 11
