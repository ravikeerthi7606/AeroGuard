
import json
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

# Fixed model parameters are shared across configurations.
BASE_PARAMETERS = {
    "objective": "reg:squarederror",
    "random_state": 42,
    "tree_method": "hist",
    "n_jobs": -1,
    "eval_metric": "rmse",
}

# Controlled hyperparameter configurations.
CONFIGURATIONS = {
    "baseline": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "depth_3": {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "depth_4": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "low_learning_rate": {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "high_learning_rate": {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "child_weight_3": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "child_weight_5": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "regularized": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
    },

    "subsample_07": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.7,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },

    "colsample_07": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 1.0,
    },
}


def build_model(parameters):
    return XGBRegressor(
        **BASE_PARAMETERS,
        **parameters,
    )


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLOADING AND PREPARING DATA")
    print("-" * 65)

    train_df, _, _ = load_cmapss_fd001(DATA_DIR)

    train_df = add_training_rul(train_df)

    train_df = add_rolling_features(
        train_df,
        windows=(5, 10),
    )

    print("Dataset shape:", train_df.shape)
    print("Features:", len(train_df.columns) - 2)
    print("RUL cap:", RUL_CAP)

    all_results = []

    total_start = time.perf_counter()

    # --------------------------------------------------
    # Run each validation split.
    # --------------------------------------------------
    for seed in SEEDS:

        print(f"\n{'=' * 65}")
        print(f"VALIDATION SPLIT SEED: {seed}")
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

        excluded_columns = {"unit_id", "RUL"}

        feature_columns = [
            column
            for column in train_split.columns
            if column not in excluded_columns
        ]

        X_train = train_split[feature_columns]
        X_validation = validation_final[feature_columns]

        y_train = train_split["RUL"].clip(upper=RUL_CAP)
        y_validation = validation_final["RUL"]

        # --------------------------------------------------
        # Evaluate every configuration on this same split.
        # --------------------------------------------------
        for config_name, config_parameters in CONFIGURATIONS.items():

            model = build_model(config_parameters)

            start = time.perf_counter()

            model.fit(
                X_train,
                y_train,
                verbose=False,
            )

            training_time = time.perf_counter() - start

            predictions = model.predict(X_validation)

            metrics = calculate_regression_metrics(
                y_validation.to_numpy(),
                predictions,
            )

            result = {
                "seed": seed,
                "configuration": config_name,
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

    # --------------------------------------------------
    # Save individual experiment results.
    # --------------------------------------------------
    results_df = pd.DataFrame(all_results)

    results_path = (
        ARTIFACT_DIR / "xgboost_hyperparameter_results.csv"
    )

    results_df.to_csv(results_path, index=False)

    # --------------------------------------------------
    # Aggregate across validation splits.
    # --------------------------------------------------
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

    print("\n\nHYPERPARAMETER OPTIMIZATION SUMMARY")
    print("=" * 90)
    print(summary.round(4).to_string())

    # --------------------------------------------------
    # Select the best configuration by mean NASA score.
    # RMSE and training time break ties.
    # --------------------------------------------------
    mean_results = (
        results_df.groupby("configuration")[metric_columns]
        .mean()
        .reset_index()
    )

    ranked_results = mean_results.sort_values(
        ["nasa_score", "rmse", "training_time_seconds"],
        ascending=True,
    )

    best_configuration = ranked_results.iloc[0]["configuration"]

    print("\nBEST CONFIGURATION")
    print("=" * 65)
    print("Configuration:", best_configuration)

    print(
        ranked_results.head(5).round(4).to_string(index=False)
    )

    best_parameters = {
        "configuration": best_configuration,
        "rul_cap": RUL_CAP,
        "validation_seeds": SEEDS,
        "parameters": CONFIGURATIONS[best_configuration],
        "mean_metrics": {
            metric: float(
                mean_results.loc[
                    mean_results["configuration"]
                    == best_configuration,
                    metric,
                ].iloc[0]
            )
            for metric in metric_columns
        },
    }

    best_path = ARTIFACT_DIR / "best_xgboost_configuration.json"

    with best_path.open("w", encoding="utf-8") as file:
        json.dump(best_parameters, file, indent=4)

    print("\nTOTAL EXPERIMENT TIME:", round(total_time, 2), "seconds")
    print("Detailed results:", results_path)
    print("Best configuration:", best_path)


if __name__ == "__main__":
    main()
