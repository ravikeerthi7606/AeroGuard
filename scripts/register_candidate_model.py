
from pathlib import Path

import mlflow
import mlflow.xgboost
import xgboost as xgb

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_candidate_500_cap100.json"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "AeroGuard-Model-Development"
REGISTERED_MODEL_NAME = "AeroGuard-RUL-XGBoost"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Configure MLflow
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# Load trained XGBoost model
model = xgb.XGBRegressor()
model.load_model(str(MODEL_PATH))

# Build an input example using the model's expected feature count.
# Actual feature names will be checked after loading.
feature_names = model.get_booster().feature_names

if not feature_names:
    raise ValueError("The model does not contain feature names.")

import pandas as pd

input_example = pd.DataFrame(
    [[0.0] * len(feature_names)],
    columns=feature_names,
)

signature = infer_signature(
    input_example,
    model.predict(input_example),
)

# Log and register model
with mlflow.start_run(run_name="Register-XGBoost-Candidate") as run:

    mlflow.log_param("model_family", "XGBoost")
    mlflow.log_param("rul_cap", 100)
    mlflow.log_param("n_estimators", 500)
    mlflow.log_param("max_depth", 4)
    mlflow.log_param("learning_rate", 0.03)
    mlflow.log_param("feature_count", len(feature_names))

    mlflow.set_tags({
        "model_role": "candidate",
        "dataset": "NASA-CMAPSS-FD001",
        "evaluation_scope": "official_test_frozen",
        "production_approved": "false",
    })

    model_info = mlflow.xgboost.log_model(
        xgb_model=model,
        artifact_path="candidate_model",
        registered_model_name=REGISTERED_MODEL_NAME,
        signature=signature,
        input_example=input_example,
        metadata={
            "project": "AeroGuard",
            "model_role": "candidate",
            "rul_cap": "100",
            "dataset": "NASA-CMAPSS-FD001",
        },
    )

    print("Model logged and registration requested.")
    print("Run ID:", run.info.run_id)
    print("Model URI:", model_info.model_uri)

# Verify registration
client = MlflowClient(tracking_uri=TRACKING_URI)

registered_versions = client.search_model_versions(
    f"name='{REGISTERED_MODEL_NAME}'"
)

print("\nRegistered model versions:")

for version in registered_versions:
    print(
        f"Name: {version.name} | "
        f"Version: {version.version} | "
        f"Status: {version.status}"
    )
