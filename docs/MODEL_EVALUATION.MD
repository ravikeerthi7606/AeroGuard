# AeroGuard — Model Evaluation and Benchmarking

**Project:** Autonomous Edge AI & MLOps Platform for Predictive Maintenance  
**Document Version:** 1.0  
**Status:** Initial Specification  
**Dataset:** NASA C-MAPSS  
**Prediction Task:** Remaining Useful Life (RUL) Regression

---

## 1. Purpose

This document defines the evaluation and benchmarking framework for AeroGuard.

The evaluation system must measure not only predictive accuracy but also the computational efficiency and operational suitability of candidate models.

The results will be consumed by the AeroGuard Multi-Objective Decision Engine to support model selection and deployment decisions.

The evaluation framework must be:

- Reproducible.
- Consistent across candidate models.
- Leakage-resistant.
- Hardware-aware.
- Explainable.
- Suitable for comparative benchmarking.

## 2. Evaluation Objectives

The evaluation framework has six primary objectives:

1. Measure RUL prediction accuracy.
2. Measure asymmetric prediction errors.
3. Compare model generalization across unseen engines.
4. Measure inference latency and throughput.
5. Measure model memory consumption and storage size.
6. Produce structured evaluation reports for model selection.

## 3. Candidate Models

The initial model comparison will include:

| Model | Category | Purpose |
|---|---|---|
| Random Forest Regressor | Ensemble learning | Baseline |
| XGBoost Regressor | Gradient boosting | Strong tabular baseline |
| LSTM | Deep learning | Sequential modelling |
| 1D CNN | Deep learning | Temporal feature extraction |

All models must use the same dataset partition and evaluation protocol when their results are compared.

Model-specific preprocessing is allowed, but the differences must be documented.

## 4. Dataset Evaluation Protocol

### 4.1 Dataset

The initial benchmark will use NASA C-MAPSS FD001.

Subsequent evaluations will include FD002, FD003, and FD004.

### 4.2 Training and Validation

The original training engines will be separated into training and validation groups using engine IDs.

All observations belonging to one engine must remain in the same partition.

### 4.3 Validation Protocol

A complete training trajectory ends at the simulated failure point, where RUL reaches zero. Evaluating only its final observation would therefore not represent the intended prediction task.

To make validation representative of the official test task:

1. Select held-out validation engines.
2. Simulate an observation cutoff before the end of each trajectory.
3. Use observations available up to that cutoff.
4. Calculate the true remaining cycles after the cutoff.
5. Predict RUL from the available observations.
6. Compare the prediction with the known remaining cycles.

Cutoff selection must be deterministic and documented.

Multiple cutoffs per validation engine may be used for additional robustness analysis, provided that observations from an engine remain in the same partition.

### 4.4 Official Test Protocol

The official C-MAPSS test dataset contains truncated engine trajectories.

The corresponding RUL file provides one ground-truth RUL value for each test engine at its final observed cycle.

The primary official benchmark will therefore compare one final-cycle prediction per test engine against its corresponding RUL label.

The test set must not be used for iterative hyperparameter tuning or model selection.

## 5. Predictive Performance Metrics

### 5.1 Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction error.

\[
RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat y_i)^2}
\]

Where:

- \(y_i\): Actual RUL.
- \(\hat y_i\): Predicted RUL.
- \(N\): Number of evaluated observations.

**Interpretation:**

- Lower RMSE is better.
- Large prediction errors receive greater penalties.
- Useful for identifying models with occasional large errors.

### 5.2 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted RUL.

\[
MAE = \frac{1}{N}\sum_{i=1}^{N}|y_i-\hat y_i|
\]

**Interpretation:**

- Lower MAE is better.
- Easy to interpret in operational cycles.
- Less sensitive to large individual errors than RMSE.

### 5.3 NASA Asymmetric Scoring Function

RUL prediction errors have different operational consequences.

For example, predicting that an engine has more remaining life than it actually does may be more dangerous than predicting a shorter remaining life.

The NASA scoring function applies asymmetric penalties.

Define:

\[
d_i = \hat y_i-y_i
\]

Then:

\[
s_i =
\begin{cases}
e^{-d_i/13}-1, & d_i < 0 \\
e^{d_i/10}-1, & d_i \geq 0
\end{cases}
\]

The total score is:

\[
S = \sum_{i=1}^{N}s_i
\]

**Interpretation:**

- Lower score is better.
- Overestimating RUL receives the steeper penalty.
- Underestimating RUL receives a less steep penalty.

The sign convention must remain consistent throughout implementation and reporting.

The official benchmark score and the exact evaluation population must be documented when comparing results with published studies.

### 5.4 Prediction Bias

Prediction bias measures systematic overestimation or underestimation.

\[
Bias = \frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)
\]

Interpretation:

- Positive bias: RUL is overestimated on average.
- Negative bias: RUL is underestimated on average.
- Bias close to zero indicates less systematic error, but does not necessarily imply good predictive accuracy.

## 6. Reliability and Generalization Metrics

Predictive accuracy alone does not establish model reliability.

Additional evaluation should include:

### 6.1 Engine-Level Error Analysis

Calculate prediction errors separately for each engine.

Analyze:

- Mean absolute error per engine.
- Maximum absolute error.
- Error distribution across engines.
- Systematic overestimation.
- Systematic underestimation.

### 6.2 Error Distribution

Report:

- Median absolute error.
- 90th percentile absolute error.
- 95th percentile absolute error.
- Maximum absolute error.

These measurements help identify models that perform well on average but fail on difficult engines.

### 6.3 Generalization Across Operating Conditions

Initially, evaluate FD001.

Later, test generalization across FD002, FD003, and FD004.

The results must clearly distinguish between:

- Training and validation performance.
- Official test performance.
- Performance on different operating conditions and fault modes.

## 7. Computational Efficiency Metrics

AeroGuard must consider deployment constraints alongside prediction quality.

### 7.1 Inference Latency

Measure the time required to produce a prediction.

Record:

- Mean latency.
- Median latency.
- P95 latency.
- P99 latency, where the number of measurements supports a meaningful estimate.

Latency should be measured separately for model-only inference and end-to-end API requests.

### 7.2 Throughput

Throughput measures the number of predictions generated per unit of time.

\[
Throughput = \frac{\text{Number of predictions}}{\text{Elapsed time}}
\]

Report the batch size and concurrency level used.

### 7.3 Memory Consumption

Measure:

- Peak CPU memory.
- Peak GPU memory, when applicable.
- Memory required to load the model.
- Additional memory during inference.

CPU and GPU measurements must be reported separately.

### 7.4 Model Size

Measure the serialized model artifact size.

Report the size in MB and identify the serialization format.

### 7.5 Hardware Metadata

Every benchmark must record:

- CPU model.
- GPU model, if used.
- Available RAM.
- GPU VRAM.
- Operating system.
- Python version.
- Framework version.
- Batch size.
- Precision or quantization format.

This is necessary for fair comparisons.

## 8. Benchmarking Protocol

### 8.1 Consistent Environment

Candidate models should be benchmarked under the same hardware and software conditions wherever possible.

### 8.2 Warm-up

Run warm-up inference iterations before measuring latency.

This reduces the impact of initialization and first-call overhead.

### 8.3 Repeated Measurements

Run multiple measurement iterations.

Report the number of iterations and summarize the resulting latency distribution.

### 8.4 Batch Size

Initially benchmark:

- Batch size 1.
- Batch size 16.
- Batch size 32.

Additional batch sizes may be introduced when justified by deployment requirements.

### 8.5 CPU and GPU

CPU inference will be the initial common comparison baseline.

GPU measurements will be performed for models and operations that support GPU inference.

CPU and GPU results must not be mixed into one ranking without accounting for the hardware difference.

## 9. Model Evaluation Report

Every model evaluation should produce a structured report.

Proposed schema:

```json
{
  "model_name": "xgboost_regressor",
  "model_version": "candidate_001",
  "dataset": "NASA_CMAPSS_FD001",
  "dataset_version": "dvc_revision",
  "evaluation_protocol": "held_out_engine_final_cycle",
  "metrics": {
    "rmse": 0.0,
    "mae": 0.0,
    "nasa_score": 0.0,
    "prediction_bias": 0.0
  },
  "resource_metrics": {
    "mean_latency_ms": 0.0,
    "p95_latency_ms": 0.0,
    "peak_memory_mb": 0.0,
    "model_size_mb": 0.0
  },
  "hardware": {
    "device": "cpu",
    "batch_size": 1
  }
}
```

The numerical values above are placeholders, not benchmark results.

The actual report must include the experiment identifier, code revision, configuration, evaluation timestamp, and relevant environment metadata.

## 10. Model Acceptance Criteria

A candidate model must satisfy configurable deployment constraints before promotion.

Potential constraints include:

- Maximum permitted RMSE.
- Maximum permitted NASA score.
- Maximum P95 inference latency.
- Maximum memory consumption.
- Maximum model artifact size.
- Minimum reliability requirements.

These thresholds will be configured according to the target deployment environment.

A model that violates a mandatory constraint must not be approved simply because it achieves better predictive accuracy.

Thresholds must be justified and calibrated using actual experimental results.

## 11. Multi-Objective Model Comparison

AeroGuard will compare multiple model-selection policies.

### Policy A — Lowest RMSE

Select the candidate with the lowest validation RMSE.

This provides a simple accuracy-focused baseline.

### Policy B — Accuracy Threshold

Reject models that fail predefined predictive performance requirements.

Select the best-performing eligible model.

### Policy C — Resource-Constrained Selection

Reject candidates that violate latency, memory, or model-size constraints.

Select the best-performing remaining candidate.

### Policy D — AeroGuard Multi-Objective Policy

Use hard constraints followed by a configurable multi-objective ranking strategy.

Potential objectives:

- Minimize RMSE.
- Minimize NASA score.
- Minimize inference latency.
- Minimize memory consumption.
- Minimize model size.

The policy may use normalized weighted scoring or Pareto-based selection.

The decision engine must record the selected model, rejected candidates, metrics, constraints, and decision explanation.

## 12. Benchmarking the Decision Engine

The custom decision engine must be evaluated independently of the predictive models.

Compare:

- Lowest-RMSE policy.
- Fixed-threshold policy.
- Resource-constrained policy.
- AeroGuard multi-objective policy.

Evaluate:

- Whether mandatory constraints are respected.
- Whether the selected model meets predictive requirements.
- Resource efficiency of selected candidates.
- Stability of decisions when constraints change.
- Consistency and explainability of decisions.

AeroGuard's value must be demonstrated through measurable improvements or useful trade-offs, not simply through the existence of a custom scoring function.

## 13. MLflow Integration

MLflow will track:

- Model parameters.
- Training metrics.
- Validation metrics.
- Official test metrics.
- Model artifacts.
- Benchmark reports.
- Dataset version references.
- Hardware metadata.
- Experiment configurations.

Each candidate model should have a traceable MLflow run.

The AeroGuard decision engine will consume structured evaluation results rather than relying on manually copied metrics.

## 14. Testing Strategy

### Metric Tests

- RMSE calculation.
- MAE calculation.
- NASA scoring function.
- Prediction bias.
- Percentile error calculations.

### Benchmark Tests

- Latency measurement.
- Memory measurement.
- Model-size measurement.
- Hardware metadata collection.

### Decision Tests

- Candidate rejection.
- Constraint enforcement.
- Candidate ranking.
- Tie handling.
- Missing metric handling.
- Invalid benchmark handling.

### Reproducibility Tests

- Same inputs produce consistent evaluation metrics.
- Evaluation reports include dataset and model version information.
- Test data is not used during candidate tuning.
- Benchmark configurations are recorded.

## 15. Expected Deliverables

At the completion of the evaluation framework, AeroGuard should contain:

1. A reusable evaluation module.
2. RMSE and MAE calculations.
3. NASA asymmetric scoring implementation.
4. Engine-level error analysis.
5. Resource benchmarking utilities.
6. Structured evaluation reports.
7. MLflow integration.
8. Model acceptance criteria.
9. Multi-objective policy comparison.
10. Automated evaluation tests.

---
