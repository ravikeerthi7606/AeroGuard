
import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"

RUN_ID = "3b224788a0cd45b48080da903e598e9a"

client = MlflowClient(tracking_uri=TRACKING_URI)

metrics = {
    "rmse": 17.887524873788315,
    "mae": 13.52960403442383,
    "nasa_score": 117.4749198483079,
    "prediction_bias": 0.22751632690429693,
    "training_time_seconds": 1.367449119995581,
}

for key, value in metrics.items():
    client.log_metric(RUN_ID, key, value)

client.set_tag(
    RUN_ID,
    "metrics_source",
    "best_xgboost_configuration.mean_metrics"
)

print("Best configuration metrics updated successfully.")

run = client.get_run(RUN_ID)
print("\nLogged metrics:")
for key, value in run.data.metrics.items():
    print(f"{key}: {value}")
