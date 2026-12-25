
import json
import time
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul, add_test_rul
from src.features.engineering import add_rolling_features
from src.evaluation.metrics import calculate_regression_metrics


DATA_DIR = "data/raw/CMAPSSData"

MODEL_DIR = Path("models")
ARTIFACT_DIR = Path("artifacts")

RUL_CAP = 100

PARAMETERS = {
    "objective": "reg:squarederror",
    "n_estimators": 500,
    "max_depth": 4,
    "learning_rate": 0.03,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "tree_method": "hist",
    "n_jobs": -1,
    "eval_metric": "rmse",
}


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLOADING OFFICIAL DATASET")
    print("=" * 65)

    train_df, test_df, final_rul = load_cmapss_fd001(DATA_DIR)

    print("Training data:", train_df.shape)
    print("Test data:", test_df.shape)
    print("Official RUL labels:", len(final_rul))

    # --------------------------------------------------
    # Prepare training data.
    # --------------------------------------------------
    train_df = add_training_rul(train_df)

    train_df = add_rolling_features(
        train_df,
        windows=(5, 10),
    )

    # --------------------------------------------------
    # Prepare official test data.
    # --------------------------------------------------
    test_df = add_test_rul(
        test_df,
        final_rul,
    )

    test_df = add_rolling_features(
        test_df,
        windows=(5, 10),
    )

    # --------------------------------------------------
    # Select final observation for every test engine.
    # --------------------------------------------------
    test_final = (
        test_df
        .sort_values(["unit_id", "cycle"])
        .groupby("unit_id")
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # Ensure feature consistency.
    # --------------------------------------------------
    excluded_columns = {"unit_id", "RUL"}

    feature_columns = [
        column
        for column in train_df.columns
        if column not in excluded_columns
    ]

    test_feature_columns = [
        column
        for column in test_final.columns
        if column not in excluded_columns
    ]

    if feature_columns != test_feature_columns:
        raise ValueError(
            "Training and test feature columns do not match."
        )

    X_train = train_df[feature_columns]
    y_train = train_df["RUL"].clip(upper=RUL_CAP)

    X_test = test_final[feature_columns]
    y_test = test_final["RUL"]

    print("\nFEATURE VALIDATION")
    print("=" * 65)
    print("Feature count:", len(feature_columns))
    print("Training matrix:", X_train.shape)
    print("Test matrix:", X_test.shape)
    print("Training target cap:", RUL_CAP)

    # --------------------------------------------------
    # Train final candidate on all training engines.
    # --------------------------------------------------
    model = XGBRegressor(**PARAMETERS)

    print("\nTRAINING FINAL CANDIDATE")
    print("=" * 65)

    training_start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        verbose=False,
    )

    training_time = time.perf_counter() - training_start

    # --------------------------------------------------
    # Predict official test engines.
    # --------------------------------------------------
    inference_start = time.perf_counter()

    predictions = model.predict(X_test)

    inference_time = time.perf_counter() - inference_start

    # --------------------------------------------------
    # Evaluate.
    # --------------------------------------------------
    metrics = calculate_regression_metrics(
        y_test.to_numpy(),
        predictions,
    )

    print("\nOFFICIAL TEST RESULTS")
    print("=" * 65)

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.6f}")

    print("Training time:", round(training_time, 4), "seconds")
    print("Inference time:", round(inference_time, 6), "seconds")
    print("Mean inference per engine:",
          round(inference_time / len(X_test) * 1000, 4), "ms")

    # --------------------------------------------------
    # Save model.
    # --------------------------------------------------
    model_path = MODEL_DIR / "xgboost_candidate_500_cap100.json"

    model.save_model(str(model_path))

    # --------------------------------------------------
    # Save predictions.
    # --------------------------------------------------
    predictions_df = pd.DataFrame({
        "unit_id": test_final["unit_id"],
        "cycle": test_final["cycle"],
        "actual_rul": y_test.to_numpy(),
        "predicted_rul": predictions,
    })

    predictions_df["error"] = (
        predictions_df["predicted_rul"]
        - predictions_df["actual_rul"]
    )

    predictions_path = (
        ARTIFACT_DIR / "experiment_009_test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------
    # Save experiment metadata.
    # --------------------------------------------------
    experiment_metadata = {
        "experiment": "Experiment 009 - Official Test Evaluation",
        "dataset": "NASA C-MAPSS FD001",
        "model": "XGBoost",
        "parameters": PARAMETERS,
        "rul_cap": RUL_CAP,
        "feature_count": len(feature_columns),
        "training_rows": len(X_train),
        "test_engines": len(X_test),
        "training_time_seconds": training_time,
        "inference_time_seconds": inference_time,
        "metrics": {
            key: float(value)
            for key, value in metrics.items()
        },
    }

    metrics_path = (
        ARTIFACT_DIR / "experiment_009_test_metrics.json"
    )

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(experiment_metadata, file, indent=4)

    print("\nSAVED ARTIFACTS")
    print("=" * 65)
    print("Model:", model_path)
    print("Predictions:", predictions_path)
    print("Metrics:", metrics_path)


if __name__ == "__main__":
    main()
