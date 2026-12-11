# AeroGuard — Experiment Log

**Project:** Autonomous Edge AI & MLOps Platform for Predictive Maintenance  
**Document Version:** 1.0  
**Status:** Active Development Log

---

## 1. Purpose

This document maintains a chronological record of experiments conducted during AeroGuard development.

It provides traceability between:

- Dataset versions.
- Feature engineering configurations.
- Model architectures.
- Hyperparameters.
- Training runs.
- Evaluation results.
- Resource benchmarks.
- Decision-engine policies.
- Deployment experiments.

Every significant experiment should be documented to ensure reproducibility and support evidence-based engineering decisions.

## 2. Experiment Documentation Rules

Each experiment must include:

1. Experiment ID.
2. Date.
3. Objective.
4. Hypothesis.
5. Dataset and version.
6. Configuration.
7. Methodology.
8. Results.
9. Observations.
10. Conclusion and next steps.

### Important Rules

- Never invent or estimate experimental results.
- Record actual measurements.
- Preserve unsuccessful experiments.
- Record configuration changes.
- Associate experiments with MLflow run IDs wherever possible.
- Associate datasets with DVC versions.
- Record hardware details for performance benchmarks.
- Distinguish measured results from hypotheses.

## 3. Development Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.10.0 |
| Git | 2.50.1 |
| DVC | 3.67.1 |
| GPU | NVIDIA RTX 2050 |
| GPU VRAM | 4 GB |
| CUDA driver compatibility | CUDA 12.5 reported |
| ML framework | To be recorded per experiment |
| CPU | To be recorded |
| System RAM | To be recorded |

Environment details should be updated whenever the hardware or software configuration changes.

## 4. Experiment Status Definitions

| Status | Meaning |
|---|---|
| Planned | Experiment is designed but not started |
| Running | Experiment is currently executing |
| Completed | Experiment finished successfully |
| Failed | Experiment encountered an execution failure |
| Rejected | Results were obtained but the approach was unsuitable |
| Repeated | Experiment was reproduced to verify results |

## 5. Experiment Index

Maintain a summary of all significant experiments here.

| Experiment ID | Category | Description | Status | MLflow Run ID |
|---|---|---|---|---|
| EXP-001 | Data Engineering | C-MAPSS ingestion and validation | Planned | — |
| EXP-002 | Feature Engineering | RUL target generation | Planned | — |
| EXP-003 | Feature Engineering | Rolling statistical features | Planned | — |
| EXP-004 | Model Training | Random Forest baseline | Planned | — |
| EXP-005 | Model Training | XGBoost baseline | Planned | — |
| EXP-006 | Evaluation | Baseline model comparison | Planned | — |
| EXP-007 | Decision Engine | Weighted multi-objective scoring | Planned | — |
| EXP-008 | Decision Engine | Pareto-based model selection | Planned | — |
| EXP-009 | Deployment | Shadow deployment simulation | Planned | — |
| EXP-010 | Deployment | Canary deployment simulation | Planned | — |
| EXP-011 | Monitoring | Data drift experiments | Planned | — |
| EXP-012 | Optimization | Model quantization and edge benchmarking | Planned | — |

These are planned experiments, not completed results.

---

## 6. Experiment Entry Template

Copy this section whenever a new experiment is conducted.

### EXP-XXX: Experiment Name

**Date:** YYYY-MM-DD  
**Category:** Data Engineering / Feature Engineering / Model Training / Evaluation / Decision Engine / Deployment / Monitoring / Optimization  
**Status:** Planned / Running / Completed / Failed / Rejected / Repeated

#### 1. Objective

What are we trying to achieve?

#### 2. Hypothesis

What do we expect to happen, and why?

#### 3. Dataset Information

- Dataset:
- Dataset subset:
- DVC version:
- Data split:
- Number of engines:
- Number of observations:
- Number of features:

#### 4. Configuration

Record:

- Model or algorithm.
- Hyperparameters.
- Feature configuration.
- Random seed.
- Preprocessing.
- Software versions.
- Hardware configuration.

#### 5. Methodology

Describe the experiment procedure.

#### 6. Results

| Metric | Result |
|---|---|
| RMSE | Not measured |
| MAE | Not measured |
| NASA score | Not measured |
| Mean latency | Not measured |
| P95 latency | Not measured |
| Peak memory | Not measured |
| Model size | Not measured |

Replace placeholders with actual measurements when available.

#### 7. Observations

Record important findings, unexpected behaviour, and limitations.

#### 8. Conclusion

Was the hypothesis supported?

What did we learn?

#### 9. Next Steps

What should be investigated next?

#### 10. Reproducibility References

- Git commit:
- DVC revision:
- MLflow experiment:
- MLflow run ID:
- Configuration file:
- Output artifact location:

---

## 7. Experiment Categories

### 7.1 Data Engineering Experiments

Examples:

- Different data validation strategies.
- Missing-value handling.
- Engine-level splitting.
- RUL target generation.
- Dataset integrity checks.

### 7.2 Feature Engineering Experiments

Examples:

- Raw sensor features.
- Rolling mean features.
- Rolling standard deviation features.
- Different rolling window sizes.
- Sensor selection.
- Feature importance analysis.

### 7.3 Model Training Experiments

Examples:

- Random Forest.
- XGBoost.
- LSTM.
- 1D CNN.
- Hyperparameter optimization.

### 7.4 Model Evaluation Experiments

Examples:

- RMSE versus MAE.
- NASA scoring comparisons.
- Engine-level error analysis.
- Cross-subset generalization.
- Latency and memory benchmarking.

### 7.5 Decision Engine Experiments

Examples:

- Lowest-RMSE policy.
- Threshold-based selection.
- Weighted multi-objective scoring.
- Pareto-based selection.
- Constraint sensitivity analysis.

### 7.6 Deployment Experiments

Examples:

- Shadow traffic replay.
- Canary traffic allocation.
- Candidate rejection.
- Failed deployment simulation.
- Automated rollback.

### 7.7 Monitoring Experiments

Examples:

- Feature distribution drift.
- Prediction distribution drift.
- Performance degradation.
- Retraining recommendations.

### 7.8 Edge Optimization Experiments

Examples:

- Original model versus optimized model.
- FP32 versus INT8.
- ONNX Runtime benchmarking.
- Model-size reduction.
- Accuracy versus latency trade-offs.

---

## 8. Decision and Findings Register

Important conclusions should be summarized here.

| Finding ID | Experiment | Finding | Resulting Action |
|---|---|---|---|
| FIND-001 | Pending | No experimental findings yet | Await data pipeline implementation |

Only add findings supported by experimental evidence.

## 9. Known Limitations and Risks

Maintain an updated list of experimental limitations.

Examples:

- Simulated engine degradation may not represent real industrial telemetry.
- Results may vary across hardware.
- Validation split choices affect reported metrics.
- Resource benchmarks can be affected by background processes.
- Drift detection does not necessarily imply model degradation.
- Simulated deployment results do not establish real production reliability.

## 10. Final Research Summary

At project completion, summarize:

1. Best-performing predictive model.
2. Best resource-efficient model.
3. Best model under defined deployment constraints.
4. Performance difference between selection policies.
5. Impact of feature engineering.
6. Impact of model optimization.
7. Deployment and rollback reliability.
8. Limitations and future research directions.

All conclusions must reference the experiments that support them.

---
