# AeroGuard — Project Roadmap

**Project:** Autonomous Edge AI & MLOps Platform for Predictive Maintenance  
**Version:** 1.0  
**Status:** Initial Development Roadmap

---

## 1. Project Goal

Build a hybrid Edge AI and MLOps platform that predicts machinery Remaining Useful Life (RUL) and autonomously evaluates, promotes, monitors, and rolls back machine learning models.

The primary engineering contribution is a resource-aware, multi-objective model lifecycle decision engine.

## 2. Development Strategy

Development will follow ten phases.

Each phase must have working deliverables and measurable acceptance criteria before moving to the next major phase.

| Phase | Focus | Priority |
|---|---|---|
| 1 | Repository and environment setup | Critical |
| 2 | Data engineering pipeline | Critical |
| 3 | Baseline ML models | Critical |
| 4 | Experiment tracking and reproducibility | Critical |
| 5 | Custom decision engine | Very high |
| 6 | Inference API | High |
| 7 | Deployment and rollback controller | Very high |
| 8 | Monitoring and drift detection | High |
| 9 | CI/CD and cloud integration | High |
| 10 | Edge optimization and benchmarking | Advanced |

---

## 3. Phase 1 — Repository and Environment Setup

### Objectives
Establish a reproducible development environment and organized repository.

### Tasks
- [x] Create Git repository.
- [x] Initialize DVC.
- [x] Configure Python virtual environment.
- [x] Create project directory structure.
- [ ] Finalize system design documentation.
- [ ] Finalize architecture decision records.
- [ ] Finalize project roadmap.
- [ ] Configure dependency management.
- [ ] Configure Ruff and Pytest.
- [ ] Establish project coding conventions.

### Deliverables
- Organized repository.
- Initial architecture documentation.
- Reproducible Python environment.
- Basic testing and code-quality configuration.

### Acceptance Criteria
- Project dependencies install successfully.
- Git and DVC work correctly.
- Tests execute successfully.
- No credentials or generated data are accidentally committed.

---

## 4. Phase 2 — Data Engineering Pipeline

### Objectives
Build a reproducible pipeline that transforms raw NASA C-MAPSS data into validated training-ready features.

### Tasks
- [ ] Obtain NASA C-MAPSS dataset.
- [ ] Implement raw data ingestion.
- [ ] Define dataset schema.
- [ ] Implement data validation.
- [ ] Handle invalid and missing observations.
- [ ] Generate RUL targets.
- [ ] Implement feature engineering.
- [ ] Create rolling statistical features.
- [ ] Split datasets by engine ID.
- [ ] Version datasets with DVC.
- [ ] Add unit tests.

### Deliverables
- Data ingestion module.
- Validation module.
- Feature engineering module.
- Reproducible DVC pipeline.
- Processed dataset.

### Acceptance Criteria
- Raw data remains unchanged.
- Dataset schema is validated.
- RUL targets are generated correctly.
- No engine appears in multiple dataset partitions.
- Pipeline can be reproduced from its documented inputs and configuration.
- Tests cover important transformations and validation failures.

---

## 5. Phase 3 — Baseline Machine Learning Models

### Objectives
Establish reliable baseline performance for RUL regression.

### Tasks
- [ ] Train Random Forest Regressor.
- [ ] Train XGBoost Regressor.
- [ ] Establish consistent validation and test protocols.
- [ ] Evaluate using RMSE.
- [ ] Evaluate using MAE.
- [ ] Implement NASA asymmetric scoring function.
- [ ] Measure inference latency.
- [ ] Measure model size and memory consumption.
- [ ] Compare baseline models.

### Deliverables
- Reproducible training modules.
- Baseline evaluation reports.
- Model artifacts.
- Model comparison results.

### Acceptance Criteria
- Both models train successfully.
- Metrics are calculated using a consistent protocol.
- Evaluation results are reproducible.
- Model resource measurements are recorded.
- The test set is not used for iterative model selection.

---

## 6. Phase 4 — Experiment Tracking and Reproducibility

### Objectives
Integrate experiment tracking and dataset versioning.

### Tasks
- [ ] Configure MLflow tracking.
- [ ] Log hyperparameters.
- [ ] Log evaluation metrics.
- [ ] Store model artifacts.
- [ ] Record dataset versions.
- [ ] Record code and configuration versions.
- [ ] Register candidate models.
- [ ] Configure PostgreSQL as the planned metadata backend.
- [ ] Document experiment reproduction.

### Deliverables
- MLflow experiment tracking.
- Model registry integration.
- Reproducible experiment records.

### Acceptance Criteria
- Every training run has a unique experiment record.
- Metrics and parameters are logged.
- Model artifacts can be retrieved.
- Experiments can be associated with their dataset and configuration versions.

---

## 7. Phase 5 — AeroGuard Multi-Objective Decision Engine

### Objectives
Develop the primary custom engineering component.

### Tasks
- [ ] Define candidate model evaluation schema.
- [ ] Define deployment constraints.
- [ ] Implement hard-constraint validation.
- [ ] Implement multi-objective scoring.
- [ ] Evaluate weighted scoring.
- [ ] Explore Pareto-based model selection.
- [ ] Generate explainable decision results.
- [ ] Implement candidate rejection.
- [ ] Implement candidate approval.
- [ ] Record decision history.
- [ ] Compare against lowest-RMSE baseline policy.

### Deliverables
- Decision engine module.
- Configurable decision policies.
- Decision logs.
- Comparative evaluation report.

### Acceptance Criteria
- Invalid candidates are rejected.
- Eligible candidates are ranked consistently.
- Decisions include explanations and relevant metrics.
- Decision outcomes are reproducible.
- Custom policy performance is compared with simpler baselines.

---

## 8. Phase 6 — Online Inference API

### Objectives
Create a reliable model inference service.

### Tasks
- [ ] Implement FastAPI application.
- [ ] Define prediction request schema.
- [ ] Implement input validation.
- [ ] Load approved model versions.
- [ ] Implement RUL prediction endpoint.
- [ ] Implement health endpoint.
- [ ] Add model-version information to responses.
- [ ] Add request and latency logging.
- [ ] Containerize the inference service.

### Deliverables
- FastAPI application.
- API documentation.
- Docker image.
- Integration tests.

### Acceptance Criteria
- Valid requests return predictions.
- Invalid requests return appropriate errors.
- Model version is traceable.
- API health checks work.
- Container starts and serves predictions successfully.

---

## 9. Phase 7 — Deployment and Rollback Controller

### Objectives
Implement controlled model deployment and recovery.

### Tasks
- [ ] Define deployment state machine.
- [ ] Implement approved-model tracking.
- [ ] Implement shadow deployment simulation.
- [ ] Implement candidate-versus-approved prediction comparison.
- [ ] Implement canary traffic simulation.
- [ ] Define deployment acceptance criteria.
- [ ] Implement automated promotion.
- [ ] Implement rollback controller.
- [ ] Record deployment events.
- [ ] Test deployment failures.

### Deliverables
- Deployment controller.
- Shadow deployment simulation.
- Canary deployment simulation.
- Rollback mechanism.
- Deployment history.

### Acceptance Criteria
- Candidate models cannot bypass approval policies.
- Shadow predictions do not affect active responses.
- Canary traffic allocation follows configured rules.
- Failed candidates trigger rollback.
- The previous approved model can be restored.
- Every deployment transition is recorded.

---

## 10. Phase 8 — Monitoring and Drift Detection

### Objectives
Monitor model behaviour and infrastructure health.

### Tasks
- [ ] Implement feature monitoring.
- [ ] Integrate Evidently.
- [ ] Detect feature distribution changes.
- [ ] Monitor prediction distributions.
- [ ] Measure model quality when labels are available.
- [ ] Integrate Prometheus.
- [ ] Configure Grafana dashboards.
- [ ] Implement monitoring event storage.
- [ ] Define retraining recommendation policy.

### Deliverables
- ML monitoring module.
- Infrastructure dashboards.
- Drift reports.
- Monitoring event records.
- Retraining recommendations.

### Acceptance Criteria
- Drift reports can be generated.
- Infrastructure metrics are available.
- Monitoring events are traceable.
- Drift alone does not automatically trigger retraining without the configured policy.
- Monitoring failures do not silently corrupt deployment decisions.

---

## 11. Phase 9 — CI/CD and Cloud Integration

### Objectives
Automate testing, training validation, and deployment workflows.

### Tasks
- [ ] Configure GitHub Actions.
- [ ] Create continuous integration workflow.
- [ ] Run automated tests.
- [ ] Run Ruff checks.
- [ ] Add training pipeline validation.
- [ ] Add Docker build workflow.
- [ ] Add deployment workflow.
- [ ] Configure cloud secrets securely.
- [ ] Configure PostgreSQL deployment.
- [ ] Configure Amazon S3 after AWS verification.
- [ ] Integrate remote DVC storage.
- [ ] Integrate MLflow artifact storage.

### Deliverables
- CI/CD workflows.
- Automated quality checks.
- Cloud deployment configuration.
- Remote artifact storage.

### Acceptance Criteria
- Pull requests run automated checks.
- Failed tests block promotion.
- Secrets are not committed.
- Docker images build successfully.
- Cloud deployment is reproducible.
- Data and model artifacts are accessible through authorized storage.

---

## 12. Phase 10 — Edge Optimization and Benchmarking

### Objectives
Investigate whether model optimization improves deployment suitability on constrained hardware.

### Tasks
- [ ] Benchmark original models.
- [ ] Export selected models to ONNX where supported.
- [ ] Evaluate ONNX Runtime.
- [ ] Explore INT8 quantization.
- [ ] Explore lower-precision model formats where supported.
- [ ] Measure latency.
- [ ] Measure memory usage.
- [ ] Measure model size.
- [ ] Compare prediction quality before and after optimization.
- [ ] Evaluate resource-aware model selection.

### Deliverables
- Optimized model artifacts.
- Edge benchmark reports.
- Accuracy-versus-resource comparison.
- Hardware-aware model evaluation.

### Acceptance Criteria
- Optimization results are reproducible.
- Model quality changes are measured.
- Latency, memory, and model size are reported.
- The decision engine can consume resource measurements.
- Any deployment improvement is demonstrated through benchmarks rather than assumptions.

---

## 13. Final Project Evaluation

The completed system will be evaluated across five dimensions.

| Dimension | Evaluation |
|---|---|
| Predictive performance | RUL prediction quality |
| Reproducibility | Dataset, experiment, and model traceability |
| Decision intelligence | Multi-objective model selection quality |
| Deployment reliability | Shadow, canary, and rollback behaviour |
| Edge efficiency | Latency, memory, and model-size improvements |

### Final Demonstration

The final demonstration should show:

1. Ingesting and validating a dataset.
2. Training multiple candidate models.
3. Comparing predictive and resource metrics.
4. Making a model promotion decision.
5. Deploying a candidate through simulated shadow/canary rollout.
6. Detecting a simulated deployment issue.
7. Rolling back to the previous approved model.
8. Displaying monitoring and decision history.

---

## 14. Development Principles

- Build working components before introducing additional infrastructure.
- Keep model training separate from inference.
- Keep the custom decision engine independent of MLflow.
- Track every model and dataset version.
- Make deployment decisions explainable.
- Test failure scenarios, not only successful execution.
- Prefer measurable improvements over unsupported performance claims.
- Document architecture changes through ADRs.

---

