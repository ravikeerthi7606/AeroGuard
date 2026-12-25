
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

CUTOFF_SCENARIOS = {
    "early": (0.30, 0.70),
    "current": (0.50, 0.90),
    "late": (0.70, 0.95),
}

CONFIGURATIONS = {
    "trees_500": {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    "trees_700": {
        "n_estimators": 700,
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
}

BASE_PARAMETERS = {
    "objective": "reg:squarederror",
    "random_state": 42,
    "tree_method": "hist",
    "n_jobs": -1,
    "eval_metric": "rmse",
}


def main():

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")

    train_df, _, _ = load_cmapss_fd001(DATA_DIR)

    train_df = add_training_rul(train_df)

    train_df = add_rolling_features(
        train_df,
        windows=(5, 10),
    )

    feature_columns = [
        column
        for column in train_df.columns
        if column not in {"unit_id", "RUL"}
    ]

    all_results = []

    total_start = time.perf_counter()

    for seed in SEEDS:

        print(f"\n{'=' * 75}")
        print(f"ENGINE SPLIT SEED: {seed}")
        print("=" * 75)

        train_split, validation_complete = split_by_engine(
            train_df,
            validation_size=0.2,
            random_state=seed,
        )

        X_train = train_split[feature_columns]
        y_train = train_split["RUL"].clip(upper=RUL_CAP)

        for scenario_name, cutoff_range in CUTOFF_SCENARIOS.items():

            validation_truncated = truncate_validation_trajectories(
                validation_complete,
                cutoff_fraction_range=cutoff_range,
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

            X_validation = validation_final[feature_columns]
            y_validation = validation_final["RUL"]

            print(
                f"\nScenario: {scenario_name} "
                f"| Cutoff: {cutoff_range}"
            )

            for config_name, config in CONFIGURATIONS.items():

                model = XGBRegressor(
                    **BASE_PARAMETERS,
                    **config,
                )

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
                    "scenario": scenario_name,
                    "cutoff_min": cutoff_range[0],
                    "cutoff_max": cutoff_range[1],
                    "configuration": config_name,
                    "n_estimators": config["n_estimators"],
                    "training_time_seconds": training_time,
                    "mean_actual_rul": float(y_validation.mean()),
                    "max_actual_rul": float(y_validation.max()),
                    **metrics,
                }

                all_results.append(result)

                print(
                    f"{config_name:12s} | "
                    f"RMSE: {metrics['rmse']:7.3f} | "
                    f"MAE: {metrics['mae']:7.3f} | "
                    f"NASA: {metrics['nasa_score']:9.3f} | "
                    f"Bias: {metrics['prediction_bias']:7.3f}"
                )

    results_df = pd.DataFrame(all_results)

    results_path = (
        ARTIFACT_DIR / "experiment_007_cutoff_sensitivity.csv"
    )

    results_df.to_csv(results_path, index=False)

    metric_columns = [
        "rmse",
        "mae",
        "nasa_score",
        "prediction_bias",
        "training_time_seconds",
        "mean_actual_rul",
    ]

    summary = (
        results_df.groupby(["scenario", "configuration"])[metric_columns]
        .agg(["mean", "std"])
    )

    print("\n\nCUTOFF SENSITIVITY SUMMARY")
    print("=" * 100)
    print(summary.round(4).to_string())

    # Compare configurations within each scenario.
    scenario_means = (
        results_df.groupby(["scenario", "configuration"])[
            ["rmse", "mae", "nasa_score"]
        ]
        .mean()
        .reset_index()
    )

    print("\nSCENARIO COMPARISON")
    print("=" * 100)
    print(
        scenario_means.sort_values(
            ["scenario", "nasa_score"]
        ).round(4).to_string(index=False)
    )

    # Count which configuration wins each seed/scenario
    # using NASA score as the primary metric.
    winners = (
        results_df.loc[
            results_df.groupby(["seed", "scenario"])["nasa_score"].idxmin()
        ]
        .groupby(["scenario", "configuration"])
        .size()
        .rename("wins")
        .reset_index()
    )

    print("\nNASA SCORE WINS")
    print("=" * 65)
    print(winners.to_string(index=False))

    print(
        "\nTotal time:",
        round(time.perf_counter() - total_start, 2),
        "seconds",
    )

    print("Saved:", results_path)


if __name__ == "__main__":
    main()
