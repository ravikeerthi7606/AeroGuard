
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DecisionStatus(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    BLOCKED = "blocked"


class CheckStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    MISSING = "missing"
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True)
class EvaluationEvidence:
    """
    Evidence collected by the model evaluator.

    None means that a measurement is unavailable.
    It must never be treated as a passing measurement.
    """

    rmse: float | None = None
    mae: float | None = None
    nasa_score: float | None = None
    prediction_bias: float | None = None

    mean_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    throughput_requests_per_second: float | None = None

    model_size_mb: float | None = None
    memory_usage_mb: float | None = None

    valid_prediction_rate: float | None = None
    failure_rate: float | None = None

    @classmethod
    def from_report(cls, report: dict[str, Any]) -> "EvaluationEvidence":
        quality = report.get("predictive_quality", {})
        performance = report.get("inference_performance", {})
        resources = report.get("resource_efficiency", {})
        reliability = report.get("reliability", {})

        return cls(
            rmse=quality.get("rmse"),
            mae=quality.get("mae"),
            nasa_score=quality.get("nasa_score"),
            prediction_bias=quality.get("prediction_bias"),

            mean_latency_ms=performance.get("mean_latency_ms"),
            p95_latency_ms=performance.get("p95_latency_ms"),
            throughput_requests_per_second=performance.get(
                "throughput_requests_per_second"
            ),

            model_size_mb=resources.get("model_size_mb"),
            memory_usage_mb=resources.get("memory_usage_mb"),

            valid_prediction_rate=reliability.get(
                "valid_prediction_rate"
            ),
            failure_rate=reliability.get("failure_rate"),
        )


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: CheckStatus
    actual_value: float | None = None
    threshold: float | None = None
    reason: str = ""


@dataclass
class PromotionDecision:
    model_name: str
    model_version: str
    status: DecisionStatus

    policy_name: str

    checks: list[CheckResult] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def passed_checks(self) -> int:
        return sum(
            check.status == CheckStatus.PASSED
            for check in self.checks
        )

    @property
    def failed_checks(self) -> int:
        return sum(
            check.status == CheckStatus.FAILED
            for check in self.checks
        )

    @property
    def missing_checks(self) -> int:
        return sum(
            check.status == CheckStatus.MISSING
            for check in self.checks
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "status": self.status.value,
            "policy_name": self.policy_name,
            "passed_checks": self.passed_checks,
            "failed_checks": self.failed_checks,
            "missing_checks": self.missing_checks,
            "reasons": self.reasons,
            "checks": [
                {
                    "name": check.name,
                    "status": check.status.value,
                    "actual_value": check.actual_value,
                    "threshold": check.threshold,
                    "reason": check.reason,
                }
                for check in self.checks
            ],
        }
