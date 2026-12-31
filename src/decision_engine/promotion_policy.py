
from pathlib import Path
from typing import Any

import yaml

from src.decision_engine.schemas import (
    CheckResult,
    CheckStatus,
    DecisionStatus,
    EvaluationEvidence,
    PromotionDecision,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = PROJECT_ROOT / "configs" / "promotion.yaml"


METRIC_GROUPS = {
    "predictive_quality": [
        "rmse",
        "mae",
        "nasa_score",
        "prediction_bias",
    ],
    "inference_performance": [
        "mean_latency_ms",
        "p95_latency_ms",
        "throughput_requests_per_second",
    ],
    "model_size": [
        "model_size_mb",
    ],
    "memory_usage": [
        "memory_usage_mb",
    ],
    "reliability": [
        "valid_prediction_rate",
        "failure_rate",
    ],
}


OPERATORS = {"min", "max", "absolute_max"}


def load_promotion_config() -> dict[str, Any]:
    if not POLICY_PATH.exists():
        raise FileNotFoundError(
            f"Promotion configuration not found: {POLICY_PATH}"
        )

    with POLICY_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict) or "promotion" not in config:
        raise ValueError("Invalid promotion configuration.")

    return config["promotion"]


def validate_policy(policy: dict[str, Any]) -> None:
    required_keys = {
        "policy_name",
        "required_evidence",
        "thresholds",
        "missing_evidence_action",
        "failed_constraint_action",
        "approval",
    }

    missing_keys = required_keys - policy.keys()

    if missing_keys:
        raise ValueError(
            f"Promotion policy missing keys: {sorted(missing_keys)}"
        )

    if policy["missing_evidence_action"] != "BLOCK":
        raise ValueError("Only BLOCK is currently supported for missing evidence.")

    if policy["failed_constraint_action"] != "REJECT":
        raise ValueError("Only REJECT is currently supported for failed constraints.")

    if not isinstance(policy["approval"].get("automatic"), bool):
        raise ValueError("approval.automatic must be a boolean.")

    thresholds = policy["thresholds"]

    for metric, rule in thresholds.items():
        if not isinstance(rule, dict):
            raise ValueError(f"Invalid threshold definition: {metric}")

        operator = rule.get("operator")
        value = rule.get("value")

        if operator not in OPERATORS:
            raise ValueError(
                f"Unsupported operator '{operator}' for {metric}."
            )

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Threshold for {metric} must be numeric.")

        import math

        if not math.isfinite(value):
            raise ValueError(f"Threshold for {metric} must be finite.")

        if metric not in {
            name for names in METRIC_GROUPS.values() for name in names
        }:
            raise ValueError(f"Unknown promotion metric: {metric}")

        if operator == "absolute_max" and value < 0:
            raise ValueError(
                f"Absolute threshold for {metric} cannot be negative."
            )


def evaluate_metric(
    metric_name: str,
    actual_value: float | None,
    rule: dict[str, Any],
) -> CheckResult:

    if actual_value is None:
        return CheckResult(
            name=metric_name,
            status=CheckStatus.MISSING,
            threshold=float(rule["value"]),
            reason=f"{metric_name} measurement is missing.",
        )

    import math

    if isinstance(actual_value, bool) or not math.isfinite(actual_value):
        return CheckResult(
            name=metric_name,
            status=CheckStatus.MISSING,
            reason=f"{metric_name} measurement is invalid.",
            threshold=float(rule["value"]),
        )

    operator = rule["operator"]
    threshold = float(rule["value"])

    if operator == "max":
        passed = actual_value <= threshold

    elif operator == "min":
        passed = actual_value >= threshold

    else:
        passed = abs(actual_value) <= threshold

    status = CheckStatus.PASSED if passed else CheckStatus.FAILED

    return CheckResult(
        name=metric_name,
        status=status,
        actual_value=float(actual_value),
        threshold=threshold,
        reason=(
            f"{metric_name} satisfies the {operator} constraint."
            if passed
            else f"{metric_name} violates the {operator} constraint."
        ),
    )


def evaluate_promotion(
    evidence: EvaluationEvidence,
    model_name: str,
    model_version: str,
) -> PromotionDecision:

    policy = load_promotion_config()
    validate_policy(policy)

    checks = []
    reasons = []

    required_groups = policy["required_evidence"]

    if not isinstance(required_groups, list):
        raise ValueError("required_evidence must be a list.")

    unknown_groups = set(required_groups) - set(METRIC_GROUPS)

    if unknown_groups:
        raise ValueError(
            f"Unknown evidence groups: {sorted(unknown_groups)}"
        )

    thresholds = policy["thresholds"]

    for group in required_groups:
        for metric_name in METRIC_GROUPS[group]:

            rule = thresholds.get(metric_name)

            if rule is None:
                checks.append(
                    CheckResult(
                        name=metric_name,
                        status=CheckStatus.MISSING,
                        reason="No threshold configured for required metric.",
                    )
                )
                continue

            actual_value = getattr(evidence, metric_name)

            result = evaluate_metric(
                metric_name=metric_name,
                actual_value=actual_value,
                rule=rule,
            )

            checks.append(result)

            if result.status == CheckStatus.MISSING:
                reasons.append(result.reason)

            elif result.status == CheckStatus.FAILED:
                reasons.append(result.reason)

    has_failures = any(
        check.status == CheckStatus.FAILED for check in checks
    )

    has_missing = any(
        check.status == CheckStatus.MISSING for check in checks
    )

    if has_failures:
        status = DecisionStatus.REJECTED

    elif has_missing:
        status = DecisionStatus.BLOCKED

    else:
        status = DecisionStatus.APPROVED

        if not policy["approval"]["automatic"]:
            reasons.append(
                "All policy checks passed; manual approval is required."
            )

    return PromotionDecision(
        model_name=model_name,
        model_version=str(model_version),
        status=status,
        policy_name=policy["policy_name"],
        checks=checks,
        reasons=reasons,
    )
