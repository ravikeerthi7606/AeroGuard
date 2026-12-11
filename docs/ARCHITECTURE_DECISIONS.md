# AeroGuard — Architecture Decision Records (ADRs)

**Project:** Autonomous Edge AI & MLOps Platform for Predictive Maintenance  
**Document Version:** 1.0  
**Status:** Initial decisions  
**Last Updated:** December 2026

---

## ADR-001: Hybrid Local/Cloud Architecture

**Status:** Accepted

### Context
AeroGuard requires model training, experiment tracking, online inference, and centralized model lifecycle management.

Running everything locally limits centralized accessibility, while moving the entire development and training workload to the cloud increases infrastructure costs.

### Decision
Adopt a hybrid architecture.

- Local environment: Development, experimentation, training, testing, and initial pipeline execution.
- Cloud environment: Planned hosting of inference services, control-plane APIs, databases, and object storage.

### Alternatives Considered
- Fully local architecture.
- Fully cloud-based architecture.
- Hybrid local/cloud architecture.

### Consequences
**Advantages**
- Lower initial infrastructure costs.
- Flexible development and experimentation.
- Gradual cloud migration.
- Separation of development and deployed services.

**Trade-offs**
- Requires secure communication between local and cloud environments.
- Introduces environment and configuration management complexity.

---

## ADR-002: PostgreSQL for Metadata and Application State

**Status:** Accepted

### Context
AeroGuard needs persistent storage for model metadata, deployment records, evaluation results, monitoring events, and decision logs.

### Decision
Use PostgreSQL as the primary relational database.

Use separate databases or schemas for MLflow metadata and AeroGuard application state, according to deployment configuration.

### Alternatives Considered
- SQLite.
- MongoDB.
- MySQL.
- PostgreSQL.

### Consequences
**Advantages**
- ACID transactions.
- Relational integrity.
- Complex querying and reporting.
- Suitable for deployment history and decision records.

**Trade-offs**
- Requires database administration and migrations.
- More infrastructure than a simple SQLite setup.

---

## ADR-003: Object Storage for Large Artifacts

**Status:** Accepted

### Context
Datasets, trained models, checkpoints, and evaluation reports can become large.

Storing these binaries directly in PostgreSQL would be inefficient.

### Decision
Use object storage for large files and PostgreSQL for structured metadata.

### Alternatives Considered
- Store all artifacts in PostgreSQL.
- Store all artifacts on a local filesystem.
- Use dedicated object storage.

### Consequences
**Advantages**
- Better separation of metadata and binary artifacts.
- Scalable artifact storage.
- Easier integration with MLflow and DVC.

**Trade-offs**
- Requires artifact access permissions.
- Introduces storage and transfer costs.

---

## ADR-004: Amazon S3 as the Planned Primary Object Store

**Status:** Accepted in principle; implementation pending AWS verification

### Context
AeroGuard uses a hybrid architecture and requires durable, remotely accessible storage for datasets and model artifacts.

### Decision
Use Amazon S3 as the planned primary object-storage service.

### Alternatives Considered
- Local filesystem.
- MinIO.
- Amazon S3.
- Other cloud object-storage services.

### Consequences
**Advantages**
- Managed cloud storage.
- Integration with AWS identity and access management.
- Suitable for centralized artifact storage.

**Trade-offs**
- Requires AWS account verification and permissions.
- Storage, request, and data-transfer costs must be monitored.
- Creates some dependency on AWS services.

### Implementation Note
S3 bucket creation and integration are deferred until AWS account verification is resolved.

---

## ADR-005: DVC for Dataset and Pipeline Versioning

**Status:** Accepted

### Context
Reproducible ML experiments require traceability between datasets, preprocessing code, model configurations, and resulting artifacts.

Git alone is not designed to efficiently version large datasets.

### Decision
Use DVC for dataset versioning and pipeline management.

Initially, use local DVC storage. Configure S3 as the remote storage later.

### Alternatives Considered
- Git LFS.
- Manual dataset management.
- DVC.
- Custom versioning scripts.

### Consequences
**Advantages**
- Dataset version tracking.
- Reproducible pipeline stages.
- Integration with Git.
- Ability to associate experiments with data versions.

**Trade-offs**
- Requires developers to understand DVC workflows.
- Remote storage configuration is an additional setup task.

---

## ADR-006: MLflow for Experiment Tracking and Model Registry

**Status:** Accepted

### Context
AeroGuard trains and compares multiple candidate models.

The system needs to track parameters, metrics, artifacts, and model versions.

### Decision
Use MLflow for:

- Experiment tracking.
- Parameter and metric logging.
- Artifact management.
- Model registration.
- Model version tracking.

The custom AeroGuard decision engine will operate alongside MLflow rather than being replaced by it.

### Alternatives Considered
- Weights & Biases.
- ClearML.
- Custom experiment tracking.
- MLflow.

### Consequences
**Advantages**
- Reproducible experiment records.
- Model lifecycle integration.
- Framework flexibility.
- Clear separation between tracking and custom decision logic.

**Trade-offs**
- Requires backend and artifact-store configuration.
- Custom deployment policies must be implemented separately.

---

## ADR-007: FastAPI for Inference and Control-Plane APIs

**Status:** Accepted

### Context
AeroGuard requires APIs for receiving prediction requests and coordinating model lifecycle operations.

### Decision
Use FastAPI for inference and control-plane services.

Potential endpoints include:

- `POST /predict`
- `GET /health`
- `GET /models`
- `GET /deployments`
- `POST /deployments`
- `POST /deployments/{deployment_id}/rollback`

Endpoint contracts will be finalized during implementation.

### Alternatives Considered
- Flask.
- Django REST Framework.
- FastAPI.

### Consequences
**Advantages**
- Automatic API documentation.
- Request and response validation.
- Asynchronous support.
- Suitable for modular API services.

**Trade-offs**
- Requires careful service and model lifecycle management.
- API availability alone does not guarantee inference reliability.

---

## ADR-008: NASA C-MAPSS for Predictive Maintenance

**Status:** Accepted

### Context
The project needs a reproducible dataset for developing and evaluating predictive maintenance algorithms.

### Decision
Use NASA C-MAPSS, beginning with FD001.

The prediction task is Remaining Useful Life regression.

### Alternatives Considered
- NASA C-MAPSS.
- Other public predictive maintenance datasets.
- Synthetic sensor data generated specifically for the project.

### Consequences
**Advantages**
- Established benchmark dataset.
- Simulated degradation trajectories.
- Multiple operating conditions and fault settings across subsets.
- Suitable for comparing regression and sequential models.

**Trade-offs**
- Simulated data does not represent every real industrial operating condition.
- Generalization to real machinery cannot be claimed from this dataset alone.

---

## ADR-009: Engine-ID-Based Dataset Splitting

**Status:** Accepted

### Context
C-MAPSS contains multiple time-series observations belonging to individual engines.

Randomly splitting individual rows can place observations from the same engine in both training and validation or test datasets.

This creates information leakage and can overstate model generalization.

### Decision
Separate training, validation, and test data by engine ID.

All observations belonging to a given engine must remain in one partition.

### Alternatives Considered
- Random row-level splitting.
- Chronological row-level splitting.
- Engine-ID-based splitting.

### Consequences
**Advantages**
- Reduces leakage between engine trajectories.
- Evaluates generalization to unseen engines.
- Provides a more defensible validation strategy.

**Trade-offs**
- Results may differ from published benchmarks that use different split protocols.
- Partition sizes depend on the number of engines.

---

## ADR-010: Multi-Objective Model Promotion

**Status:** Accepted

### Context
Selecting a model based only on RMSE ignores computational constraints and deployment reliability.

A highly accurate model may be unsuitable for an edge environment because of memory requirements or inference latency.

### Decision
Develop a custom multi-objective decision engine.

The initial policy will combine:

1. Predictive performance.
2. Inference latency.
3. Memory consumption.
4. Model size.
5. Reliability and deployment constraints.

Hard constraints will reject candidates that violate mandatory deployment requirements. Eligible candidates will be ranked using a configurable multi-objective policy.

The custom policy will be compared with simpler baselines, including lowest-RMSE selection.

### Alternatives Considered
- Lowest-RMSE selection.
- Fixed metric thresholds.
- Weighted multi-objective scoring.
- Pareto-based candidate selection.

### Consequences
**Advantages**
- Considers operational constraints.
- Makes model promotion more explainable.
- Creates a measurable custom engineering contribution.

**Trade-offs**
- Requires justified thresholds and weights.
- Different objectives may conflict.
- Decision quality must be validated experimentally.

---

## ADR-011: Shadow and Canary Deployment Simulation

**Status:** Accepted

### Context
Model updates should be evaluated before replacing the currently approved model.

The initial project environment does not have access to real industrial sensor traffic.

### Decision
Implement shadow and canary deployment simulations using replayed C-MAPSS sensor observations.

**Shadow mode:** Candidate predictions are generated but do not affect the active response.

**Canary mode:** A controlled fraction of simulated requests is routed to the candidate.

### Alternatives Considered
- Immediate model replacement.
- Shadow deployment.
- Canary deployment.
- Full production deployment.

### Consequences
**Advantages**
- Safer model transition experiments.
- Repeatable deployment tests.
- Ability to compare candidate and approved model behaviour.

**Trade-offs**
- Simulation cannot establish real industrial deployment reliability.
- Traffic replay must be designed to represent the intended evaluation conditions.

---

## ADR-012: Monitoring and Retraining Policy

**Status:** Accepted

### Context
Changes in sensor distributions or operating conditions can affect model behaviour.

However, data drift does not necessarily imply that predictive performance has degraded.

### Decision
Use Evidently for ML monitoring and Prometheus with Grafana for infrastructure monitoring.

Drift detection will initially generate monitoring events and retraining recommendations rather than automatically triggering retraining.

### Alternatives Considered
- Infrastructure-only monitoring.
- Fixed-schedule retraining.
- Automatic retraining whenever drift is detected.
- Evidence-based retraining recommendations.

### Consequences
**Advantages**
- Separates infrastructure health from model quality.
- Reduces unnecessary retraining.
- Makes retraining decisions traceable.

**Trade-offs**
- Reliable model-quality assessment may require delayed ground-truth labels.
- Monitoring thresholds require experimentation and calibration.

---

## 16. Decision Review Policy

Architecture decisions are not permanent.

An ADR may be updated when:

- Experimental results invalidate an assumption.
- Infrastructure requirements change.
- A better technical alternative is demonstrated.
- Performance or cost measurements justify a different approach.

Every change should record its rationale and implementation impact.

---
