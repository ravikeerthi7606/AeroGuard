# AeroGuard — Data Engineering Pipeline

**Project:** Autonomous Edge AI & MLOps Platform for Predictive Maintenance  
**Document Version:** 1.0  
**Status:** Initial Specification  
**Dataset:** NASA C-MAPSS  
**Initial Subset:** FD001  
**Prediction Task:** Remaining Useful Life (RUL) Regression

---

## 1. Purpose

This document defines the data engineering architecture for AeroGuard.

The pipeline transforms raw NASA C-MAPSS engine degradation data into validated, versioned, and model-ready datasets.

The pipeline must be:

- Reproducible.
- Testable.
- Configurable.
- Leakage-resistant.
- Traceable to its source data.
- Consistent between training and inference.

## 2. Dataset Overview

### 2.1 NASA C-MAPSS

NASA C-MAPSS is a simulated turbofan engine degradation dataset.

It contains multiple engine trajectories, with sensor measurements recorded over successive operating cycles.

The dataset contains four subsets:

| Subset | Operating conditions | Fault modes |
|---|---|---|
| FD001 | One | One |
| FD002 | Six | One |
| FD003 | One | Two |
| FD004 | Six | Two |

AeroGuard will initially use FD001 to establish the data pipeline before expanding to the other subsets.

### 2.2 Dataset Files

The initial FD001 files are:

```text
train_FD001.txt
test_FD001.txt
RUL_FD001.txt
```

**Training file**

Contains complete degradation trajectories for training engines.

**Test file**

Contains truncated trajectories for separate test engines.

**RUL file**

Contains the ground-truth RUL at the final observed cycle of each corresponding test engine.

### 2.3 Raw Data Schema

The C-MAPSS text files contain 26 columns without a header row.

| Column | Description |
|---|---|
| 1 | Engine/unit ID |
| 2 | Operational cycle |
| 3–5 | Operational settings |
| 6–26 | Sensor measurements 1–21 |

The ingestion module will assign explicit column names.

Proposed naming convention:

```text
unit_id
cycle
setting_1
setting_2
setting_3
sensor_1
sensor_2
...
sensor_21
```

## 3. Directory Structure

```text
data/
│
├── raw/
│   └── CMAPSSData/
│       ├── train_FD001.txt
│       ├── test_FD001.txt
│       └── RUL_FD001.txt
│
├── interim/
│   ├── validated/
│   └── transformed/
│
└── processed/
    ├── train/
    ├── validation/
    └── test/
```

### Storage Responsibilities

**Raw**

Original downloaded data. Never modify these files during preprocessing.

**Interim**

Validated and intermediate transformations.

**Processed**

Final feature datasets used for training, validation, and evaluation.

## 4. Pipeline Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS Files] --> B[Data Ingestion]
    B --> C[Schema Validation]
    C --> D[Data Quality Checks]
    D --> E[Engine-Level Processing]
    E --> F[RUL Target Generation]
    F --> G[Feature Engineering]
    G --> H[Engine-Level Dataset Splitting]
    H --> I[Preprocessing]
    I --> J[Processed Datasets]
    J --> K[DVC Versioning]
    K --> L[Model Training]
```

## 5. Stage 1 — Data Ingestion

### Objectives

Load raw C-MAPSS files into structured DataFrames.

### Responsibilities

- Read whitespace-separated text files.
- Assign the correct column names.
- Preserve original engine IDs and cycle numbers.
- Load test RUL labels separately.
- Record source filenames and dataset subset.
- Check whether required files exist.

### Expected Output

Three structured datasets:

- Training observations.
- Test observations.
- Test ground-truth RUL labels.

### Validation Requirements

- Each row must contain exactly 26 values.
- Engine IDs must be valid.
- Cycle numbers must be positive integers.
- Operational settings and sensor values must be numeric.

## 6. Stage 2 — Schema and Data Validation

The validation module checks whether the ingested dataset satisfies expected structural and quality requirements.

### 6.1 Structural Validation

- Expected column count.
- Expected column names.
- Correct data types.
- Non-empty dataset.
- Valid engine IDs.
- Valid cycle numbers.

### 6.2 Data Quality Validation

- Missing values.
- Infinite values.
- Duplicate engine-cycle records.
- Duplicate observations.
- Invalid numerical values.
- Unexpected engine IDs.
- Non-monotonic cycle sequences.

### 6.3 Engine-Level Validation

For each engine:

- Cycles should be unique.
- Cycles should be in ascending order after sorting.
- The first observed cycle should be valid.
- No duplicate engine-cycle combinations should exist.

### Validation Behaviour

The pipeline should distinguish between:

**Errors:** Conditions that make processing unsafe, such as malformed columns or duplicate engine-cycle records.

**Warnings:** Conditions requiring investigation but not necessarily invalidating the dataset, such as unexpected sensor distributions.

Validation results should be recorded in a report.

## 7. Stage 3 — Engine-Level Processing

C-MAPSS contains time-series observations grouped by engine.

Before generating temporal features:

1. Group observations by engine ID.
2. Sort each engine's observations by cycle.
3. Perform transformations independently for each engine.
4. Avoid combining observations from different engines.

This is essential for correct temporal feature engineering.

## 8. Stage 4 — RUL Target Generation

Remaining Useful Life is the number of operational cycles remaining before the defined end-of-life point.

### 8.1 Training Target

For a training engine, let:

- \(C_{\max}\) = final observed cycle for that engine.
- \(C_t\) = current cycle.

The uncapped RUL target is:

\[
RUL_t = C_{\max} - C_t
\]

Example:

| Engine | Cycle | Final cycle | RUL |
|---|---:|---:|---:|
| 1 | 1 | 192 | 191 |
| 1 | 2 | 192 | 190 |
| 1 | 100 | 192 | 92 |
| 1 | 192 | 192 | 0 |

### 8.2 Piecewise RUL Target

Early engine operation may contain a relatively stable period before noticeable degradation.

A configurable RUL cap can be introduced:

\[
RUL_t^{capped} = \min(RUL_t, RUL_{max})
\]

For example, if:

\[
RUL_{max}=125
\]

then any RUL above 125 is replaced with 125.

The initial experiments will compare capped and uncapped targets rather than assuming one is universally better.

### 8.3 Test Target Generation

The test engines are truncated before failure.

Therefore, their final observed cycle is not necessarily their end-of-life cycle.

The corresponding `RUL_FD001.txt` value supplies the remaining cycles after the final observed test cycle.

For a test engine:

\[
RUL_t = RUL_{final} + (C_{final} - C_t)
\]

Where:

- \(RUL_{final}\) is the supplied RUL label.
- \(C_{final}\) is the last observed test cycle.
- \(C_t\) is the current observed cycle.

The test labels must be aligned with test engines in the dataset's original engine order.

The test RUL file provides one label per test engine, not one label per observation.

If capped RUL targets are used during training, the same target transformation must be applied consistently during evaluation.

## 9. Stage 5 — Feature Engineering

Feature engineering transforms raw sensor measurements into useful model inputs.

### 9.1 Initial Features

The initial feature set includes:

- Operational settings.
- Sensor measurements.
- Current cycle.
- Engine-relative cycle information, where justified.

### 9.2 Rolling Statistical Features

Rolling statistics capture local changes in sensor behaviour.

For selected sensors:

**Rolling mean**

\[
\mu_t = \frac{1}{w}\sum_{i=t-w+1}^{t}x_i
\]

**Rolling standard deviation**

\[
\sigma_t =
\sqrt{\frac{1}{w-1}\sum_{i=t-w+1}^{t}(x_i-\mu_t)^2}
\]

Where:

- \(x_i\) is a sensor observation.
- \(w\) is the rolling window size.

Initial window sizes to investigate:

- 5 cycles.
- 10 cycles.
- 20 cycles.

Rolling calculations must be performed separately for each engine.

At cycle \(t\), features may use observations up to and including cycle \(t\), but never future observations.

### 9.3 Feature Selection

Not all sensor measurements necessarily provide useful predictive information.

Feature selection experiments may consider:

- Constant or nearly constant sensors.
- Correlation with RUL.
- Sensor variability.
- Model-based feature importance.
- Validation performance.

Feature selection must use training data only.

## 10. Stage 6 — Dataset Splitting

### 10.1 Why Engine-Level Splitting?

Randomly splitting individual rows can place observations from the same engine in training and validation datasets.

This introduces leakage because the model may encounter related observations from the same engine in both partitions.

### 10.2 Training and Validation

The original C-MAPSS training file contains complete trajectories for the training engines.

AeroGuard will split these engines into:

- Training engines.
- Validation engines.

The split will be deterministic and configurable.

A group-based splitting strategy will ensure that all observations from one engine remain in one partition.

### 10.3 Test Dataset

The official C-MAPSS test file and its RUL labels will remain separate from training and validation.

The official test dataset will be reserved for final evaluation after model selection.

### 10.4 Leakage Prevention Rules

- Never split individual engine observations randomly.
- Never allow an engine ID in multiple partitions.
- Fit preprocessing transformations using training data only.
- Apply fitted transformations to validation and test data.
- Do not use test labels for feature selection or hyperparameter tuning.
- Do not use future sensor observations to construct current-cycle features.

## 11. Stage 7 — Preprocessing

Preprocessing may include:

- Missing-value handling where justified.
- Feature scaling.
- Sensor normalization.
- Feature filtering.
- Transformation of numerical variables.

### Important Rules

1. Fit scalers on training data only.
2. Persist fitted preprocessing parameters.
3. Apply the same transformations during inference.
4. Avoid fitting transformations on validation or test data.
5. Keep preprocessing configuration versioned.

Tree-based models such as Random Forest and XGBoost will initially be evaluated without mandatory feature scaling.

Scaling requirements for neural models will be evaluated separately.

## 12. Stage 8 — Processed Dataset Storage

The final datasets will be stored under:

```text
data/processed/
│
├── train/
│   └── FD001_train.parquet
│
├── validation/
│   └── FD001_validation.parquet
│
└── test/
    ├── FD001_test.parquet
    └── FD001_test_labels.parquet
```

Parquet is the planned storage format because it supports efficient columnar access and preserves data types.

The actual file format may be adjusted if experimental requirements justify it.

## 13. Stage 9 — DVC Integration

DVC will track the data pipeline and its outputs.

Initial stages may include:

1. Ingestion.
2. Validation.
3. Target generation.
4. Feature engineering.
5. Dataset splitting.
6. Preprocessing.

The pipeline should use configuration files to control:

- Dataset subset.
- Validation split seed.
- Validation proportion.
- RUL cap.
- Rolling window sizes.
- Selected sensors.
- Preprocessing options.

Initially, DVC will use local storage.

Amazon S3 remote storage will be configured after AWS account verification is resolved.

## 14. Stage 10 — Testing Strategy

### Unit Tests

Test individual functions:

- Column naming.
- Data loading.
- Schema validation.
- Missing-value detection.
- Duplicate detection.
- RUL generation.
- Rolling feature generation.
- Dataset splitting.
- Preprocessing.

### Integration Tests

Test:

- Complete ingestion-to-processing workflow.
- DVC pipeline execution.
- Output file generation.
- Consistent train/validation/test schemas.

### Critical Data Tests

| Test | Expected result |
|---|---|
| Duplicate engine-cycle record | Validation failure |
| Missing required column | Validation failure |
| Invalid cycle value | Validation failure |
| RUL calculation | Exact expected targets |
| Rolling feature generation | No cross-engine leakage |
| Dataset split | Disjoint engine IDs |
| Test RUL alignment | Correct engine-label mapping |
| Preprocessing | No fitting on validation/test |

## 15. Reproducibility and Traceability

Every processed dataset should be associated with:

- Source dataset and subset.
- Source file checksums.
- Pipeline version.
- Configuration.
- Validation report.
- Feature definitions.
- Split seed.
- Preprocessing parameters.
- DVC version or revision.

This makes it possible to identify exactly how a model's training dataset was produced.

## 16. Expected Final Output

At the completion of this pipeline, AeroGuard should have:

1. Validated raw C-MAPSS data.
2. Correctly generated RUL targets.
3. Engine-level train/validation/test partitions.
4. Engine-safe temporal features.
5. Reusable preprocessing transformations.
6. Versioned processed datasets.
7. Automated data quality tests.
8. A reproducible DVC pipeline.

---
