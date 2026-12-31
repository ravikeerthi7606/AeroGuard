
import json
from pathlib import Path
from time import perf_counter_ns
import psutil
import os
import numpy as np
import xgboost as xgb

from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_test_rul
from src.features.engineering import add_rolling_features
from src.evaluation.model_evaluator import evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_candidate_500_cap100.json"
OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "candidate_evaluation.json"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "CMAPSSData" 


def main():
    # 1. Load official test dataset and RUL labels
    _, test_df, official_rul = load_cmapss_fd001(DATA_PATH)

    # 2. Reconstruct test RUL targets
    test_df = add_test_rul(test_df, official_rul)

    # 3. Generate exactly the same features used during training
    test_features = add_rolling_features(test_df)

    # 4. Select the final observation for each engine
    final_observations = (
        test_features
        .sort_values(["unit_id", "cycle"])
        .groupby("unit_id", sort=True)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    feature_columns = [
        column
        for column in final_observations.columns
        if column not in ["unit_id", "RUL"]
    ]

    X_test = final_observations[feature_columns]
    y_true = final_observations["RUL"].to_numpy()

    # 5. Load candidate model
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))

    if model.get_booster().num_features() != len(feature_columns):
        raise ValueError("Model and evaluation feature counts do not match.")

    # 6. Warm-up predictions (excluded from measurements)
    warmup_input = X_test.iloc[[0]]

    for _ in range(10):
        model.predict(warmup_input)

    # 7. Measure one request per engine
    predictions = []
    actual_values = []
    inference_times_ms = []

    successful_requests = 0
    failed_requests = 0
    valid_predictions = 0
    invalid_predictions = 0

    for index in range(len(X_test)):
        request = X_test.iloc[[index]]

        start = perf_counter_ns()

        try:
            prediction = model.predict(request)
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000

            successful_requests += 1

            prediction_value = float(prediction[0])

            if not np.isfinite(prediction_value):
                invalid_predictions += 1
                failed_requests += 1
                continue

            valid_predictions += 1
            predictions.append(prediction_value)
            actual_values.append(float(y_true[index]))
            inference_times_ms.append(elapsed_ms)

        except Exception as exc:
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000

            failed_requests += 1
            print(f"Request {index} failed: {exc}")

    total_requests = len(X_test)

    valid_prediction_rate = valid_predictions / total_requests
    failure_rate = failed_requests / total_requests

    y_true_valid = np.asarray(actual_values)
    y_pred = np.asarray(predictions)
    inference_times_ms = np.asarray(inference_times_ms)

    process = psutil.Process(os.getpid())
    process_memory_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    # 8. Evaluate candidate model
    report = evaluate_model(
        y_true=y_true_valid,
        y_pred=y_pred,
        inference_times_ms=inference_times_ms,
        model_path=MODEL_PATH,
    )

    report["model"] = "AeroGuard-RUL-XGBoost"
    report["model_version"] = 1
    report["dataset"] = "NASA-CMAPSS-FD001"
    report["evaluation_scope"] = "official_test_frozen"
    report["inference_method"] = "sequential_single_engine_requests"
    report["reliability"] = {
    "total_requests": total_requests,
    "successful_requests": successful_requests,
    "valid_predictions": valid_predictions,
    "invalid_predictions": invalid_predictions,
    "failed_requests": failed_requests,
    "valid_prediction_rate": valid_prediction_rate,
    "failure_rate": failure_rate,
}
    report["resource_efficiency"]["memory_usage_mb"] = (
    float(process_memory_mb)
)
    report["measurement_status"]["memory_usage"] = "measured"
    report["measurement_status"]["reliability"] = "measured"

    # 9. Save report
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n===== AEROGUARD CANDIDATE EVALUATION =====")

    print("\nPredictive quality:")
    for key, value in report["predictive_quality"].items():
        print(f"{key}: {value:.6f}")

    print("\nInference performance:")
    for key, value in report["inference_performance"].items():
        print(f"{key}: {value}")

    print("\nResource efficiency:")
    for key, value in report["resource_efficiency"].items():
        print(f"{key}: {value:.6f}")

    print("\nMeasurement status:")
    for key, value in report["measurement_status"].items():
        print(f"{key}: {value}")

    print(f"\nSaved evaluation report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
