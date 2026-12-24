
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul
from src.data.splitting import split_by_engine
from src.data.validation import truncate_validation_trajectories
from src.features.engineering import add_rolling_features
from src.training.baseline import build_xgboost_baseline
from src.evaluation.metrics import calculate_regression_metrics


DATA_DIR = "data/raw/CMAPSSData"
MODEL_DIR = Path("models")
ARTIFACT_DIR = Path("artifacts")

RANDOM_STATE = 42


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Load FD001 data
    # --------------------------------------------------
    print("\nLOADING DATASET")
    print("-" * 50)

    train_df, test_df, final_rul = load_cmapss_fd001(DATA_DIR)

    print("Training rows:", len(train_df))
    print("Training engines:", train_df["unit_id"].nunique())
    print("Official test engines:", test_df["unit_id"].nunique())

    # --------------------------------------------------
    # 2. Generate training targets and features
    # --------------------------------------------------
    print("\nGENERATING FEATURES")
    print("-" * 50)

    train_df = add_training_rul(train_df)

    train_df = add_rolling_features(
        train_df,
        windows=(5, 10),
    )

    # --------------------------------------------------
    # 3. Split by engine
    # --------------------------------------------------
    train_split, validation_complete = split_by_engine(
        train_df,
        validation_size=0.2,
        random_state=RANDOM_STATE,
    )

    # --------------------------------------------------
    # 4. Simulate incomplete validation trajectories
    # --------------------------------------------------
    validation_truncated = truncate_validation_trajectories(
        validation_complete,
        cutoff_fraction_range=(0.5, 0.9),
        random_state=RANDOM_STATE,
    )

    # Evaluate one prediction per validation engine:
    # its final observed cycle.
    validation_final = (
        validation_truncated
        .sort_values(["unit_id", "cycle"])
        .groupby("unit_id")
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 5. Select model input features
    # --------------------------------------------------
    excluded_columns = {"unit_id", "RUL"}

    feature_columns = [
        column
        for column in train_split.columns
        if column not in excluded_columns
    ]

    X_train = train_split[feature_columns]
    y_train = train_split["RUL"]

    X_validation = validation_final[feature_columns]
    y_validation = validation_final["RUL"]

    if not X_train.columns.equals(X_validation.columns):
        raise ValueError("Training and validation feature columns differ.")

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training features contain non-finite values.")

    if not np.isfinite(X_validation.to_numpy(dtype=float)).all():
        raise ValueError("Validation features contain non-finite values.")

    print("\nDATASET SUMMARY")
    print("-" * 50)

    print("Training matrix:", X_train.shape)
    print("Validation matrix:", X_validation.shape)
    print("Number of features:", len(feature_columns))
    print("Training engines:", train_split["unit_id"].nunique())
    print("Validation engines:", validation_final["unit_id"].nunique())

    # --------------------------------------------------
    # 6. Build and train XGBoost
    # --------------------------------------------------
    model = build_xgboost_baseline(
        random_state=RANDOM_STATE,
    )

    print("\nTRAINING XGBOOST BASELINE")
    print("-" * 50)

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        verbose=False,
    )

    training_time = time.perf_counter() - start_time

    # --------------------------------------------------
    # 7. Validation predictions
    # --------------------------------------------------
    print("\nEVALUATING VALIDATION SET")
    print("-" * 50)

    inference_start = time.perf_counter()

    predictions = model.predict(X_validation)

    total_inference_time = time.perf_counter() - inference_start

    metrics = calculate_regression_metrics(
        y_validation.to_numpy(),
        predictions,
    )

    # --------------------------------------------------
    # 8. Save model
    # --------------------------------------------------
    model_path = MODEL_DIR / "xgboost_baseline.json"
    model.save_model(str(model_path))

    # --------------------------------------------------
    # 9. Save experiment results
    # --------------------------------------------------
    experiment_results = {
        "experiment_name": "xgboost_baseline_fd001",
        "dataset": "NASA C-MAPSS FD001",
        "model": "XGBRegressor",
        "random_state": RANDOM_STATE,
        "training_engines": int(train_split["unit_id"].nunique()),
        "validation_engines": int(validation_final["unit_id"].nunique()),
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_validation)),
        "feature_count": int(len(feature_columns)),
        "training_time_seconds": float(training_time),
        "validation_inference_time_seconds": float(total_inference_time),
        "mean_inference_time_ms": float(
            total_inference_time / len(X_validation) * 1000
        ),
        "metrics": metrics,
        "parameters": model.get_params(),
    }

    metrics_path = ARTIFACT_DIR / "baseline_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(experiment_results, file, indent=4, default=str)

    # --------------------------------------------------
    # 10. Display results
    # --------------------------------------------------
    print("\nBASELINE RESULTS")
    print("-" * 50)

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.6f}")

    print(f"\nTraining time: {training_time:.4f} seconds")
    print(f"Total validation inference time: {total_inference_time:.6f} seconds")
    print(
        "Mean inference time per engine: "
        f"{experiment_results['mean_inference_time_ms']:.4f} ms"
    )

    print("\nSAVED ARTIFACTS")
    print("-" * 50)

    print("Model:", model_path)
    print("Metrics:", metrics_path)

    print("\nBASELINE EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
