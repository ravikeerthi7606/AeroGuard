# AeroGuard — Multi-Objective Model Decision Engine

**Project:** Autonomous Edge AI & MLOps Platform for Predictive Maintenance  
**Document Version:** 1.0  
**Status:** Initial Technical Specification  
**Component:** AeroGuard Control Plane

---

## 1. Overview

The AeroGuard Decision Engine is the central intelligence component responsible for evaluating candidate machine learning models and recommending whether they should be approved for deployment.

Traditional model deployment pipelines often select models based primarily on predictive accuracy.

However, the most accurate model is not necessarily the most suitable for a resource-constrained deployment environment.

A model may have:

- Better predictive accuracy but higher inference latency.
- Lower prediction error but excessive memory consumption.
- Larger model size than the deployment environment permits.
- Unreliable performance across different engine trajectories.

AeroGuard addresses these limitations through a configurable multi-objective decision engine.

The engine evaluates candidate models using predictive performance, computational efficiency, reliability, and deployment constraints.

## 2. Primary Objective

The decision engine must answer:

**Which candidate model provides the best acceptable trade-off between predictive quality, computational efficiency, and deployment reliability under the current deployment constraints?**

The engine should produce an explainable decision rather than simply returning a model identifier.

## 3. Position Within AeroGuard Architecture

The decision engine sits between model evaluation and model deployment.

```mermaid
flowchart TD
    A[MLflow Model Registry] --> B[Candidate Model]
    B --> C[Evaluation Results]
    C --> D[Resource Benchmark Results]
    D --> E[Decision Engine]

    E --> F[Data Validation]
    F --> G[Hard Constraint Evaluation]

    G -->|Failed| H[Reject Candidate]
    G -->|Passed| I[Multi-Objective Ranking]

    I --> J[Decision Explanation]
    J --> K{Decision}

    K -->|Reject| H
    K -->|Approve| L[Model Approval]
    K -->|Further Evaluation| M[Evaluation Queue]

    L --> N[Deployment Controller]
```

### Responsibilities

- Receive candidate evaluation results.
- Validate evaluation evidence.
- Enforce deployment constraints.
- Compare candidate models.
- Rank eligible candidates.
- Generate explainable decisions.
- Record decision history.
- Recommend model approval or rejection.

The decision engine does not train models or directly execute deployments. These responsibilities remain with their respective subsystems.

## 4. Input Data Contract

The engine receives structured evaluation information for every candidate model.

### 4.1 Predictive Metrics

| Metric | Objective | Direction |
|---|---|---|
| RMSE | Minimize | Lower is better |
| MAE | Minimize | Lower is better |
| NASA score | Minimize | Lower is better |
| Prediction bias | Control | Near zero preferred |
| P95 absolute error | Minimize | Lower is better |

### 4.2 Resource Metrics

| Metric | Objective | Direction |
|---|---|---|
| Mean inference latency | Minimize | Lower is better |
| P95 inference latency | Minimize | Lower is better |
| Peak memory | Minimize | Lower is better |
| Model size | Minimize | Lower is better |
| Throughput | Maximize | Higher is better |

### 4.3 Reliability Information

Potential reliability measurements:

- Performance variation across validation engines.
- Prediction error distribution.
- Invalid prediction rate.
- Model loading success.
- Inference failure rate.
- Performance under simulated operating-condition changes.

Reliability metrics must be based on actual evaluation evidence. Missing measurements must not be interpreted as perfect reliability.

### 4.4 Candidate Metadata

Every candidate should include:

- Model name.
- Model version.
- MLflow run ID.
- Dataset version.
- Evaluation protocol.
- Code revision.
- Benchmark environment.
- Evaluation timestamp.

## 5. Decision Engine Architecture

The engine will consist of six logical modules.

### 5.1 Candidate Validator

Checks whether candidate evaluation information is complete and valid.

Responsibilities:

- Validate required fields.
- Check metric types and ranges.
- Detect missing values.
- Check model and dataset version references.
- Verify evaluation protocol compatibility.
- Check benchmark metadata.

Candidates with invalid or incomplete evidence must not proceed to ranking.

### 5.2 Constraint Manager

Stores deployment requirements.

Example constraints:

| Constraint | Example configuration |
|---|---:|
| Maximum RMSE | Configurable |
| Maximum P95 latency | Configurable |
| Maximum memory | Configurable |
| Maximum model size | Configurable |
| Maximum NASA score | Configurable |

These values are illustrative configuration fields, not established performance thresholds.

Constraints should be defined according to the intended deployment environment.

### 5.3 Hard Constraint Evaluator

Evaluates whether a candidate satisfies mandatory requirements.

For candidate \(m\):

\[
Eligible(m)=
\begin{cases}
1, & \text{if all mandatory constraints pass}\\
0, & \text{otherwise}
\end{cases}
\]

Example:

A candidate may achieve the lowest RMSE but still be rejected if its P95 inference latency exceeds the deployment limit.

Hard constraints take precedence over weighted scoring.

### 5.4 Multi-Objective Ranking Engine

Ranks candidates that pass the mandatory constraints.

The initial implementation will support:

1. Weighted normalized scoring.
2. Pareto-based selection.

These methods will be compared experimentally.

### 5.5 Decision Explainer

Generates an explanation describing:

- Why a candidate passed or failed.
- Which constraints were violated.
- Which metrics influenced its ranking.
- Why another candidate was preferred.
- Whether further evaluation is required.

### 5.6 Decision Logger

Records every decision and its supporting evidence.

The decision history must be immutable from the perspective of ordinary application operations. Corrections should create new records rather than silently rewriting historical decisions.

## 6. Decision Algorithm

The initial decision workflow consists of seven stages.

### Stage 1 — Candidate Collection

Retrieve eligible candidate models and their evaluation reports.

### Stage 2 — Evidence Validation

Check:

- Required metrics.
- Model identity.
- Dataset identity.
- Evaluation protocol.
- Benchmark environment.
- Metric validity.

Invalid candidates are rejected from the current evaluation cycle.

### Stage 3 — Hard Constraint Evaluation

Apply mandatory deployment limits.

For example:

- Maximum permitted latency.
- Maximum memory consumption.
- Maximum model size.
- Minimum predictive quality.

Candidates violating mandatory requirements are excluded from ranking.

### Stage 4 — Metric Normalization

Metrics have different units and numerical ranges.

Before combining them, normalize the eligible candidates' metrics.

For a metric where lower is better:

\[
N_i =
\frac{x_i-x_{min}}{x_{max}-x_{min}}
\]

For a metric where higher is better:

\[
N_i =
\frac{x_{max}-x_i}{x_{max}-x_{min}}
\]

Where:

- \(x_i\) is the candidate's metric value.
- \(x_{min}\) is the minimum observed value.
- \(x_{max}\) is the maximum observed value.

The normalized score ranges from 0 to 1, with lower values representing better performance.

If all candidates have the same metric value, assign the same normalized value to all candidates for that metric.

Normalization parameters must be recorded with the decision.

### Stage 5 — Weighted Multi-Objective Scoring

The initial scoring approach will use a configurable weighted sum.

\[
Score(m)=
w_1N_{RMSE}+
w_2N_{NASA}+
w_3N_{Latency}+
w_4N_{Memory}+
w_5N_{Size}
\]

Subject to:

\[
\sum_{i=1}^{5}w_i=1
\]

Where:

- \(w_1\): Predictive RMSE importance.
- \(w_2\): NASA score importance.
- \(w_3\): Latency importance.
- \(w_4\): Memory importance.
- \(w_5\): Model-size importance.

The candidate with the lowest weighted score is preferred.

The weights must be configurable and justified by deployment requirements.

The initial implementation will not assume that one weight configuration is universally optimal.

### Stage 6 — Pareto-Based Selection

Weighted scoring can hide trade-offs between objectives.

For example:

- Model A has better predictive accuracy.
- Model B has lower latency.
- Model C has lower memory consumption.

A candidate is Pareto-dominated when another candidate is at least as good across all objectives and strictly better in at least one.

Pareto-based selection identifies candidates that are not dominated by another candidate.

These candidates form the Pareto frontier.

The engine will explore Pareto-based selection as an alternative to weighted scoring.

### Stage 7 — Final Decision

The engine produces one of the following decisions:

| Decision | Meaning |
|---|---|
| APPROVE | Candidate is eligible for deployment consideration |
| REJECT | Candidate violates requirements or is unsuitable |
| FURTHER_EVALUATION | More evidence is required |
| RETAIN_CURRENT | No candidate justifies replacing the approved model |

Approval is a prerequisite for deployment, not proof that deployment has already succeeded.

The deployment controller handles the actual rollout.

## 7. Decision Policy Modes

AeroGuard will support multiple policies to enable meaningful comparisons.

### Policy A — Lowest-RMSE Selection

Select the model with the lowest validation RMSE.

Purpose: Establish an accuracy-only baseline.

### Policy B — Threshold-Based Selection

Reject models that violate predictive quality thresholds.

Purpose: Establish a simple quality-gated baseline.

### Policy C — Resource-Constrained Selection

Apply hard resource limits and choose the best-performing eligible model.

Purpose: Evaluate the impact of deployment constraints.

### Policy D — Weighted Multi-Objective Selection

Apply hard constraints followed by normalized weighted scoring.

Purpose: Balance multiple objectives.

### Policy E — Pareto-Based Selection

Identify non-dominated candidates and apply a documented secondary selection rule.

Purpose: Preserve important trade-offs without immediately collapsing every objective into one score.

## 8. Decision Example

Consider three hypothetical models:

| Metric | Model A | Model B | Model C |
|---|---:|---:|---:|
| RMSE | 12.0 | 13.0 | 11.5 |
| P95 latency (ms) | 90 | 35 | 140 |
| Memory (MB) | 500 | 180 | 700 |
| Model size (MB) | 80 | 25 | 120 |

Suppose the deployment environment has a maximum P95 latency of 100 ms and a maximum memory budget of 600 MB.

- Model A passes both resource constraints.
- Model B passes both resource constraints.
- Model C fails both resource constraints.

Model C is rejected before weighted scoring.

The decision engine then compares Models A and B using the configured predictive and resource objectives.

The example illustrates why the lowest-RMSE candidate should not automatically be selected.

These values are illustrative, not actual AeroGuard benchmark results.

## 9. Decision Output Schema

Each decision should produce a structured result.

Example:

```json
{
  "decision_id": "decision_001",
  "policy": "weighted_multi_objective",
  "selected_model": "xgboost_candidate_001",
  "decision": "APPROVE",
  "eligible_candidates": [
    "random_forest_candidate_001",
    "xgboost_candidate_001"
  ],
  "rejected_candidates": [
    {
      "model": "lstm_candidate_001",
      "reason": "P95 latency exceeded deployment limit"
    }
  ],
  "scores": {
    "random_forest_candidate_001": 0.42,
    "xgboost_candidate_001": 0.28
  },
  "constraints_satisfied": true,
  "explanation": "The selected candidate satisfied all mandatory constraints and achieved the best weighted score.",
  "timestamp": "ISO-8601 timestamp"
}
```

All example values are placeholders.

The production schema must additionally retain:

- Candidate evaluation identifiers.
- Model and dataset versions.
- Constraint configuration version.
- Weight configuration.
- Normalization parameters.
- Benchmark hardware metadata.
- Policy version.
- Decision-engine version.

## 10. Decision History and Database Integration

PostgreSQL will store decision metadata.

Proposed tables:

### model_evaluations

Stores evaluation reports and their references.

### decision_logs

Stores:

- Decision ID.
- Policy name and version.
- Candidate identifiers.
- Decision outcome.
- Scores.
- Explanation.
- Timestamp.

### deployment_events

Stores deployment state transitions and their associated decisions.

### model_approvals

Stores approved model versions and approval evidence.

The decision engine must preserve the link between an approval and the evaluation evidence that justified it.

## 11. Failure Handling

The engine must fail safely.

| Failure | Expected behaviour |
|---|---|
| Missing RMSE | Reject evaluation as incomplete |
| Missing latency | Reject or request benchmarking |
| Invalid metric value | Reject candidate |
| No eligible candidate | Retain current approved model |
| Equal candidate scores | Apply documented tie-breaking rule |
| Database unavailable | Do not claim decision persistence succeeded |
| Evaluation protocol mismatch | Request compatible evaluation |
| Stale evaluation evidence | Request reevaluation |
| Missing current approved model | Require explicit recovery or initialization procedure |

A decision-engine failure must never silently promote an unvalidated candidate.

The existing approved model should remain available unless an explicit safety or operational policy requires otherwise.

## 12. Decision Explainability

Every decision must be explainable.

The explanation should answer:

1. Which candidates were evaluated?
2. Which candidates were rejected?
3. Which constraints were applied?
4. Which metrics influenced the ranking?
5. Why was the selected model preferred?
6. What evidence supports the decision?

This will make AeroGuard's model promotion process auditable.

## 13. Testing Strategy

### Unit Tests

- Metric normalization.
- Weighted scoring.
- Pareto dominance.
- Constraint validation.
- Candidate ranking.
- Tie-breaking.
- Decision explanation generation.

### Integration Tests

- MLflow evaluation retrieval.
- Decision-engine input validation.
- PostgreSQL decision persistence.
- Model approval integration.
- Deployment-controller integration.

### Failure Tests

- Missing evaluation metrics.
- Invalid benchmark results.
- No eligible candidate.
- Database failures.
- Stale evaluation reports.
- Conflicting deployment constraints.

### Benchmark Tests

Compare all decision policies using the same candidate evaluation records.

Measure:

- Selected-model predictive performance.
- Resource consumption of selected models.
- Constraint violations.
- Selection stability.
- Decision reproducibility.
- Decision execution time.

## 14. Research and Engineering Evaluation

The custom decision engine must demonstrate measurable value.

The primary experimental comparison will be:

**Baseline:** Lowest-RMSE model selection.

**Proposed approach:** Multi-objective selection using predictive quality and computational constraints.

Research questions:

1. Does multi-objective selection identify models that are more suitable for constrained deployment?
2. How much predictive performance is traded for lower latency or memory usage?
3. Does Pareto-based selection preserve useful trade-offs compared with weighted scoring?
4. How sensitive are decisions to changes in deployment constraints?
5. Are decisions stable and reproducible across repeated evaluations?

The evaluation must report trade-offs honestly. A lower latency result alone does not establish that the overall system is better.

## 15. Implementation Roadmap

Implementation will proceed incrementally.

**Step 1:** Define evaluation input and output schemas.

**Step 2:** Implement candidate validation.

**Step 3:** Implement hard constraint evaluation.

**Step 4:** Implement metric normalization.

**Step 5:** Implement weighted scoring.

**Step 6:** Implement Pareto-based candidate selection.

**Step 7:** Implement decision explanations.

**Step 8:** Integrate MLflow and PostgreSQL.

**Step 9:** Add unit and integration tests.

**Step 10:** Benchmark policies against baseline selection strategies.

## 16. Expected Deliverables

- Candidate evaluation schema.
- Configurable constraint manager.
- Candidate validation module.
- Hard constraint evaluator.
- Weighted multi-objective scoring engine.
- Pareto selection implementation.
- Explainable decision outputs.
- Decision history storage.
- Policy comparison benchmark.
- Automated test suite.

---
