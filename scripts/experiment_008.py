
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

RUL_CAPS = [100, 125, 150, None]

CUTOFF_SCENARIOS = {
    "early": (0.30, 0.70),
    "current": (0.50, 0.90),
    "late": (0.70, 0.95),
}

MODEL_PARAMETERS = {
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

    results = []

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

        # Generate each validation scenario once.
        # All target caps use exactly the same validation rows.
        validation_scenarios = {}

        for scenario_name, cutoff_range in CUTOFF_SCENARIOS.items():

            truncated = truncate_validation_trajectories(
                validation_complete,
                cutoff_fraction_range=cutoff_range,
                random_state=seed,
            )

            final_rows = (
                truncated
                .sort_values(["unit_id", "cycle"])
                .groupby("unit_id")
                .tail(1)
                .sort_values("unit_id")
                .reset_index(drop=True)
            )

            validation_scenarios[scenario_name] = final_rows

        # Test every cap against every scenario.
        for cap in RUL_CAPS:

            if cap is None:
                y_train = train_split["RUL"]
                cap_name = "uncapped"
            else:
                y_train = train_split["RUL"].clip(upper=cap)
                cap_name = f"cap_{cap}"

            print(f"\nTraining target: {cap_name}")

            model = XGBRegressor(**MODEL_PARAMETERS)

            start = time.perf_counter()

            model.fit(
                X_train,
                y_train,
                verbose=False,
            )

            training_time = time.perf_counter() - start

            for scenario_name, validation_final in (
                validation_scenarios.items()
            ):

                X_validation = validation_final[feature_columns]
                y_validation = validation_final["RUL"]

                predictions = model.predict(X_validation)

                metrics = calculate_regression_metrics(
                    y_validation.to_numpy(),
                    predictions,
                )

                result = {
                    "seed": seed,
                    "scenario": scenario_name,
                    "target_cap": cap_name,
                    "training_time_seconds": training_time,
                    "mean_actual_rul": float(y_validation.mean()),
                    "max_actual_rul": float(y_validation.max()),
                    "mean_predicted_rul": float(predictions.mean()),
                    "max_predicted_rul": float(predictions.max()),
                    **metrics,
                }

                results.append(result)

                print(
                    f"{scenario_name:10s} | "
                    f"RMSE: {metrics['rmse']:7.3f} | "
                    f"MAE: {metrics['mae']:7.3f} | "
                    f"NASA: {metrics['nasa_score']:9.3f} | "
                    f"Bias: {metrics['prediction_bias']:8.3f} | "
                    f"Mean prediction: {predictions.mean():7.2f}"
                )

    results_df = pd.DataFrame(results)

    results_path = (
        ARTIFACT_DIR / "experiment_008_rul_cap_sensitivity.csv"
    )

    results_df.to_csv(results_path, index=False)

    metric_columns = [
        "rmse",
        "mae",
        "nasa_score",
        "prediction_bias",
        "mean_predicted_rul",
        "max_predicted_rul",
    ]

    summary = (
        results_df
        .groupby(["scenario", "target_cap"])[metric_columns]
        .agg(["mean", "std"])
    )

    print("\n\nEXPERIMENT 008 SUMMARY")
    print("=" * 105)
    print(summary.round(4).to_string())

    # Rank target caps independently for each scenario.
    mean_results = (
        results_df
        .groupby(["scenario", "target_cap"])[
            ["rmse", "mae", "nasa_score", "prediction_bias"]
        ]
        .mean()
        .reset_index()
    )

    print("\nTARGET CAP RANKING BY SCENARIO")
    print("=" * 105)

    for scenario in CUTOFF_SCENARIOS:

        scenario_results = (
            mean_results[
                mean_results["scenario"] == scenario
            ]
            .sort_values("nasa_score")
        )

        print(f"\n{scenario.upper()}")
        print(scenario_results.round(4).to_string(index=False))

    print("\nTotal time:", round(
        time.perf_counter() - total_start, 2
    ), "seconds")

    print("Saved:", results_path)


if __name__ == "__main__":
    main()
