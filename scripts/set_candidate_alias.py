
from mlflow.tracking import MlflowClient

client = MlflowClient(
    tracking_uri="http://127.0.0.1:5000"
)

MODEL_NAME = "AeroGuard-RUL-XGBoost"
VERSION = "1"

# Assign the candidate alias
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="candidate",
    version=VERSION,
)

# Verify
model_version = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="candidate",
)

print("Candidate alias assigned successfully.")
print("Model:", model_version.name)
print("Version:", model_version.version)
print("Alias: candidate")
