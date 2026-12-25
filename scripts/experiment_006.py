
import time
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul
from src.data.splitting import split_by_engine
from src.data.validation import truncate_validation_trajectories
from src.features.engineering import add_rolling_features
from src.evaluation.metrics import calculate_regression_metrics


DATA_DIR = "data/raw/CMAPSSData"
ARTIFACT_DIR = Path("artifacts")

SEEDS = [11, 21, 42, 84, 101]
RUL_CAP = 100

BASE_PARAMETERS = {
    "objective": "reg:squarederror",
    "max_depth": 4,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "tree_method": "hist",
    "n_jobs": -1,
    "eval_metric": "rmse",
}

CONFIGURATIONS = {
    "lr_003_trees_300": {
        "n_estimators": 300,
        "learning_rate": 0.03,
    },
    "lr_003_trees_500": {
        "n_estimators": 500,
        "learning_rate": 0.03,
    },
    "lr_003_trees_700": {
        "n_estimators": 700,
        "learning_rate": 0.03,
    },
    "lr_005_trees_300": {
        "n_estimators": 300,
        "learning_rate": 0.05,
    },
    "lr_005_trees_500": {
        "n_estimators": 500,
        "learning_rate": 0.05,
    },
    "lr_005_trees_700": {
        "n_estimators": 700,
        "learning_rate": 0.05,
    },
}


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")

    train_df, _, _ = load_cmapss_fd001(DATA_DIR)

    train_df = add_training_rul(train_df)
    train_df = add_rolling_features(train_df, windows=(5, 10))

    print("Dataset:", train_df.shape)

    excluded_columns = {"unit_id", "RUL"}

    feature_columns = [
        column
        for column in train_df.columns
        if column not in excluded_columns
    ]

    all_results = []

    total_start = time.perf_counter()

    for seed in SEEDS:

        print(f"\n{'=' * 65}")
        print(f"VALIDATION SEED: {seed}")
        print("=" * 65)

        train_split, validation_complete = split_by_engine(
            train_df,
            validation_size=0.2,
            random_state=seed,
        )

        validation_truncated = truncate_validation_trajectories(
            validation_complete,
            cutoff_fraction_range=(0.5, 0.9),
            random_state=seed,
        )

        validation_final = (
            validation_truncated
            .sort_values(["unit_id", "cycle"])
            .groupby("unit_id")
            .tail(1)
            .sort_values("unit_id")
            .reset_index(drop=True)
        )

        X_train = train_split[feature_columns]
        y_train = train_split["RUL"].clip(upper=RUL_CAP)

        X_validation = validation_final[feature_columns]
        y_validation = validation_final["RUL"]

        for config_name, config in CONFIGURATIONS.items():

            model = XGBRegressor(
                **BASE_PARAMETERS,
                **config,
            )

            start = time.perf_counter()

            model.fit(X_train, y_train, verbose=False)

            training_time = time.perf_counter() - start

            predictions = model.predict(X_validation)

            metrics = calculate_regression_metrics(
                y_validation.to_numpy(),
                predictions,
            )

            result = {
                "seed": seed,
                "configuration": config_name,
                "n_estimators": config["n_estimators"],
                "learning_rate": config["learning_rate"],
                "training_time_seconds": training_time,
                **metrics,
            }

            all_results.append(result)

            print(
                f"{config_name:22s} | "
                f"RMSE: {metrics['rmse']:7.3f} | "
                f"MAE: {metrics['mae']:7.3f} | "
                f"NASA: {metrics['nasa_score']:9.3f} | "
                f"Bias: {metrics['prediction_bias']:7.3f} | "
                f"Time: {training_time:6.2f}s"
            )

    total_time = time.perf_counter() - total_start

    results_df = pd.DataFrame(all_results)

    results_path = ARTIFACT_DIR / "experiment_006_results.csv"
    results_df.to_csv(results_path, index=False)

    metric_columns = [
        "rmse",
        "mae",
        "nasa_score",
        "prediction_bias",
        "training_time_seconds",
    ]

    summary = results_df.groupby("configuration")[
        metric_columns
    ].agg(["mean", "std"])

    print("\n\nEXPERIMENT 006 SUMMARY")
    print("=" * 85)
    print(summary.round(4).to_string())

    means = (
        results_df.groupby(
            ["learning_rate", "n_estimators"]
        )[metric_columns]
        .mean()
        .reset_index()
        .sort_values("nasa_score")
    )

    print("\nLEARNING RATE / TREE COUNT COMPARISON")
    print("=" * 85)
    print(means.round(4).to_string(index=False))

    print("\nTOTAL TIME:", round(total_time, 2), "seconds")
    print("Results saved:", results_path)


if __name__ == "__main__":
    main()
