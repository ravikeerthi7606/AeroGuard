# AeroGuard — System Design

**Project:** Autonomous Edge AI & MLOps Platform for Predictive Maintenance  
**Version:** 1.0  
**Status:** Initial Architecture  
**Primary task:** Remaining Useful Life (RUL) prediction

---

## 1. Project Overview

AeroGuard is a hybrid Edge AI and MLOps platform designed to automate the lifecycle of predictive maintenance models.

The platform uses machine learning to estimate the Remaining Useful Life (RUL) of machinery from sensor measurements. Beyond generating predictions, AeroGuard introduces an autonomous model lifecycle control plane that evaluates candidate models and makes deployment decisions using predictive performance, reliability, and computational efficiency.

The system aims to automate:

- Data ingestion and validation.
- Feature engineering and dataset versioning.
- Model training and experiment tracking.
- Model evaluation and comparison.
- Resource-aware model selection.
- Controlled model deployment.
- Performance and data-drift monitoring.
- Model rollback and retraining decisions.

**Core engineering question:**

Can an autonomous model lifecycle controller make better deployment decisions by jointly considering predictive performance, reliability, and computational cost?

## 2. Problem Statement

Traditional predictive maintenance systems often focus on training a model and deploying it as an inference service.

However, a model with better predictive accuracy may also have higher inference latency, greater memory consumption, or reduced reliability under changing operating conditions.

Deploying a model based only on predictive accuracy can therefore lead to unsuitable deployment decisions.

AeroGuard addresses this problem through a decision engine that evaluates models against multiple objectives and deployment constraints.

## 3. Project Objectives

1. Develop a reproducible predictive maintenance ML pipeline.
2. Implement and compare multiple RUL regression models.
3. Track experiments and model artifacts using MLflow.
4. Version datasets and pipeline stages using DVC.
5. Develop a custom multi-objective model decision engine.
6. Simulate shadow and canary deployment strategies.
7. Monitor model performance, data drift, and infrastructure metrics.
8. Implement automated rollback and retraining recommendations.
9. Evaluate deployment decisions through measurable benchmarks.
10. Explore model optimization for resource-constrained edge environments.

## 4. Dataset and Machine Learning Task

### 4.1 Dataset

The initial dataset will be NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation).

The project will begin with FD001 and subsequently evaluate FD002, FD003, and FD004.

The dataset contains simulated engine degradation trajectories and sensor measurements under different operating conditions.

### 4.2 Prediction Task

The task is Remaining Useful Life regression.

Given historical sensor observations from an engine, the model estimates the number of remaining operational cycles before the defined end-of-life condition.

### 4.3 Initial Models

| Model | Purpose |
|---|---|
| Random Forest Regressor | Initial baseline |
| XGBoost Regressor | Gradient-boosting baseline |
| LSTM | Sequential time-series modelling |
| 1D CNN | Temporal feature extraction |

### 4.4 Evaluation Metrics

- RMSE: Root Mean Squared Error.
- MAE: Mean Absolute Error.
- NASA asymmetric scoring function.
- Inference latency.
- Model size.
- Memory consumption.

Train, validation, and test partitions must be separated by engine ID to prevent information leakage between time-series observations belonging to the same engine.

## 5. High-Level System Architecture

AeroGuard consists of three major subsystems:

1. Offline ML Pipeline.
2. AeroGuard Control Plane.
3. Online Inference and Monitoring Platform.

### 5.1 Architecture Flow

```mermaid
flowchart TD
    A[NASA C-MAPSS Dataset] --> B[Data Ingestion]
    B --> C[Data Validation]
    C --> D[Feature Engineering]
    D --> E[DVC Versioning]

    E --> F[Model Training]
    F --> G[MLflow Tracking]
    G --> H[Model Evaluation]

    H --> I[AeroGuard Decision Engine]
    I --> J{Deployment Decision}

    J -->|Reject| K[Retain Existing Model]
    J -->|Approve| L[Model Registry]

    L --> M[Deployment Controller]
    M --> N[Shadow / Canary Simulation]
    N --> O[Online Inference API]

    O --> P[Monitoring]
    P --> Q{Health Assessment}

    Q -->|Healthy| R[Continue / Promote]
    Q -->|Unhealthy| S[Rollback Controller]
    Q -->|Drift Detected| T[Retraining Recommendation]

    S --> L
    T --> F
```

## 6. Offline ML Pipeline

The offline pipeline is responsible for preparing data, training models, and generating evaluation evidence.

### 6.1 Data Ingestion

Responsibilities:

- Load NASA C-MAPSS files.
- Validate expected columns and data types.
- Check missing values and invalid observations.
- Store the original dataset without modifying it.

Raw data will be stored under `data/raw/`.

### 6.2 Data Validation

Validation checks include:

- Schema consistency.
- Missing-value checks.
- Duplicate observations.
- Invalid sensor measurements.
- Engine-cycle consistency.
- Dataset integrity.

Invalid data should be rejected or flagged before feature engineering.

### 6.3 Feature Engineering

Initial features may include:

- Engine operating settings.
- Sensor measurements.
- Rolling means.
- Rolling standard deviations.
- Lagged sensor measurements.
- Cycle-based degradation features.

The RUL target will be calculated from the engine's operational cycle history, using the project's defined target transformation.

Processed datasets will be stored under `data/processed/`.

### 6.4 Dataset Versioning

DVC will manage dataset and pipeline versioning.

Initially, the project will use local DVC storage. Amazon S3 integration will be introduced after AWS account verification is resolved.

### 6.5 Model Training

Training experiments will initially use Random Forest and XGBoost.

Later experiments will introduce LSTM and 1D CNN models.

Training configurations, hyperparameters, metrics, and model artifacts will be tracked through MLflow.

### 6.6 Model Evaluation

Every candidate model must be evaluated against a consistent validation dataset.

Evaluation will consider:

- Predictive accuracy.
- Reliability across engine units.
- Computational requirements.
- Model size.
- Inference latency.

A candidate should not be promoted simply because it has the lowest RMSE.

## 7. AeroGuard Control Plane

The control plane is the primary custom engineering component of AeroGuard.

It coordinates model evaluation, promotion, deployment, monitoring decisions, and rollback.

### 7.1 Model Decision Engine

The decision engine receives evaluation results and resource measurements for candidate models.

It evaluates candidates using:

- Predictive performance.
- Reliability.
- Inference latency.
- Memory consumption.
- Model storage size.
- Deployment constraints.

The initial implementation will use configurable hard constraints and a multi-objective scoring or ranking strategy.

The engine must also support a baseline policy, such as selecting the model with the lowest validation RMSE, so that the value of the custom decision strategy can be measured.

### 7.2 Model Promotion

The decision engine produces a recommendation:

- Reject candidate.
- Retain current production model.
- Approve candidate for deployment.
- Request further evaluation.

Approved candidates are registered and associated with their evaluation evidence.

### 7.3 Deployment Controller

The deployment controller manages model rollout.

Initial deployment strategies:

**Shadow deployment**

The candidate receives replayed or duplicated inputs, but its predictions do not affect the active service response.

**Canary deployment**

A controlled proportion of simulated traffic is routed to the candidate. The proportion increases only when defined acceptance criteria are satisfied.

These strategies will initially be demonstrated through controlled traffic replay and simulation, not a real industrial deployment.

### 7.4 Rollback Controller

The rollback controller restores the previously approved model when a deployment violates defined health or acceptance criteria.

Rollback events must be recorded with:

- Candidate model version.
- Previous approved model version.
- Triggering condition.
- Relevant metrics.
- Timestamp.
- Rollback outcome.

## 8. Online Inference and Monitoring Platform

### 8.1 Inference API

FastAPI will expose prediction endpoints.

Responsibilities:

- Receive sensor or feature inputs.
- Validate incoming requests.
- Load the approved model.
- Generate RUL predictions.
- Return prediction results and model-version information.
- Record relevant inference metrics.

### 8.2 Monitoring

Monitoring will be divided into two categories.

**ML monitoring**

Evidently will be evaluated for:

- Feature distribution changes.
- Data drift.
- Prediction distribution changes.
- Model quality when ground-truth labels become available.

**Infrastructure monitoring**

Prometheus and Grafana will be used to monitor:

- Request latency.
- Request volume.
- Error rates.
- CPU utilization.
- Memory utilization.
- Service health.

### 8.3 Retraining Decisions

A drift event should not automatically trigger retraining.

The monitoring system will first evaluate the severity and persistence of the detected change, available labels, and model performance evidence.

The initial system will generate retraining recommendations. Automated retraining can be introduced after the decision policy has been validated.

## 9. Infrastructure Architecture

AeroGuard will use a hybrid local/cloud architecture.

### 9.1 Local Environment

Used for:

- Development.
- Dataset exploration.
- Model training.
- Pipeline development.
- Testing.
- Initial MLflow and DVC experiments.
- Docker-based local services.

### 9.2 Cloud Environment

Planned responsibilities:

- Hosted inference service.
- Control-plane APIs.
- PostgreSQL database.
- Object storage.
- Centralized monitoring.

Cloud deployment will be introduced incrementally.

### 9.3 Database

PostgreSQL will store application and control-plane metadata.

Potential application entities include:

- Models.
- Model evaluations.
- Deployments.
- Deployment events.
- Decision logs.
- Monitoring events.
- Rollback history.

Large model binaries and datasets will be stored separately in object storage.

### 9.4 Object Storage

Amazon S3 is the planned primary object-storage service.

It will eventually store:

- Raw and processed datasets.
- DVC-managed data.
- MLflow artifacts.
- Approved model artifacts.
- Evaluation reports.
- Monitoring reports.

S3 configuration is deferred until AWS account verification is resolved.

## 10. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Classical ML | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Data versioning | DVC |
| Experiment tracking | MLflow |
| Backend API | FastAPI |
| Database | PostgreSQL |
| Object storage | Amazon S3 (planned) |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| ML monitoring | Evidently |
| Infrastructure monitoring | Prometheus, Grafana |
| Testing | Pytest |
| Code quality | Ruff |
| Edge optimization | ONNX Runtime and quantization (planned) |

## 11. Security and Reliability

The system should follow these principles:

- Never commit cloud credentials or API secrets.
- Use environment variables and managed secret storage.
- Apply least-privilege access to cloud resources.
- Validate API inputs.
- Maintain model-version traceability.
- Preserve the last approved model for recovery.
- Record deployment and rollback events.
- Separate experimental models from approved models.
- Use health checks and explicit deployment acceptance criteria.

## 12. Testing Strategy

Testing will cover multiple levels.

**Unit testing**

- Data validation.
- Feature transformations.
- RUL target generation.
- Model evaluation.
- Decision-engine calculations.
- Deployment policy logic.

**Integration testing**

- DVC pipeline execution.
- MLflow experiment tracking.
- PostgreSQL interactions.
- FastAPI inference.
- Monitoring integration.

**System testing**

- End-to-end training and evaluation.
- Candidate model promotion.
- Shadow and canary simulation.
- Rollback execution.
- Recovery after simulated failures.

## 13. Benchmarking and Research Evaluation

AeroGuard's custom decision engine must be evaluated against simpler baseline policies.

Potential comparison policies:

1. Lowest-RMSE model selection.
2. Accuracy-threshold-based promotion.
3. Resource-constrained model selection.
4. AeroGuard multi-objective decision policy.

Evaluation dimensions:

- Prediction quality.
- Model rejection and acceptance decisions.
- Inference latency.
- Memory usage.
- Deployment success.
- Rollback behaviour.
- Decision stability under changing constraints.

Results should be reproducible and recorded with model versions, dataset versions, configurations, and evaluation metrics.

## 14. Known Limitations

- NASA C-MAPSS is simulated engine degradation data, not live industrial telemetry.
- Initial shadow and canary deployments are simulations.
- Ground-truth RUL may not be immediately available during online inference.
- Drift detection does not necessarily indicate a reduction in predictive accuracy.
- Automated retraining and deployment decisions require safeguards.
- Cloud deployment depends on infrastructure availability and account verification.

## 15. Future Enhancements

- Evaluate all four C-MAPSS subsets.
- Introduce advanced sequential models.
- Add quantized model inference.
- Evaluate ONNX Runtime for edge deployment.
- Introduce hardware-aware model selection.
- Add automated retraining workflows.
- Evaluate decision-engine performance under changing resource constraints.
- Extend the architecture to additional predictive maintenance datasets.

---

