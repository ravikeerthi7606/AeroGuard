
import json
from pathlib import Path
from time import perf_counter_ns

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
    inference_times_ms = []

    for index in range(len(X_test)):
        request = X_test.iloc[[index]]

        start = perf_counter_ns()
        prediction = model.predict(request)
        end = perf_counter_ns()

        predictions.append(float(prediction[0]))
        inference_times_ms.append((end - start) / 1_000_000)

    y_pred = np.asarray(predictions)
    inference_times_ms = np.asarray(inference_times_ms)

    # 8. Evaluate candidate model
    report = evaluate_model(
        y_true=y_true,
        y_pred=y_pred,
        inference_times_ms=inference_times_ms,
        model_path=MODEL_PATH,
    )

    report["model"] = "AeroGuard-RUL-XGBoost"
    report["model_version"] = 1
    report["dataset"] = "NASA-CMAPSS-FD001"
    report["evaluation_scope"] = "official_test_frozen"
    report["inference_method"] = "sequential_single_engine_requests"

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
