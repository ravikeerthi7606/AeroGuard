
import json
import time
from pathlib import Path

import pandas as pd

from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul
from src.data.splitting import split_by_engine
from src.data.validation import truncate_validation_trajectories
from src.features.engineering import add_rolling_features
from src.training.baseline import build_xgboost_baseline
from src.evaluation.metrics import calculate_regression_metrics


DATA_DIR = "data/raw/CMAPSSData"
ARTIFACT_DIR = Path("artifacts")

RANDOM_STATE = 42
RUL_CAP = 125


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Load data
    # --------------------------------------------------
    train_df, _, _ = load_cmapss_fd001(DATA_DIR)

    # Generate uncapped targets first.
    train_df = add_training_rul(train_df)

    # Generate features once so both experiments use
    # exactly the same feature values.
    train_df = add_rolling_features(
        train_df,
        windows=(5, 10),
    )

    # --------------------------------------------------
    # 2. Identical engine-level split
    # --------------------------------------------------
    train_split, validation_complete = split_by_engine(
        train_df,
        validation_size=0.2,
        random_state=RANDOM_STATE,
    )

    # --------------------------------------------------
    # 3. Identical validation cutoffs
    # --------------------------------------------------
    validation_truncated = truncate_validation_trajectories(
        validation_complete,
        cutoff_fraction_range=(0.5, 0.9),
        random_state=RANDOM_STATE,
    )

    validation_final = (
        validation_truncated
        .sort_values(["unit_id", "cycle"])
        .groupby("unit_id")
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 4. Prepare shared features
    # --------------------------------------------------
    excluded_columns = {"unit_id", "RUL"}

    feature_columns = [
        column
        for column in train_split.columns
        if column not in excluded_columns
    ]

    X_train = train_split[feature_columns]
    X_validation = validation_final[feature_columns]

    # Ground-truth validation RUL is always uncapped.
    y_validation = validation_final["RUL"]

    # Experiment 001: original uncapped training targets.
    y_train_uncapped = train_split["RUL"]

    # Experiment 002: capped training targets.
    y_train_capped = y_train_uncapped.clip(upper=RUL_CAP)

    # --------------------------------------------------
    # 5. Train and evaluate both experiments
    # --------------------------------------------------
    experiment_results = {}
    prediction_reports = []

    experiments = {
        "uncapped": y_train_uncapped,
        "capped_125": y_train_capped,
    }

    for experiment_name, y_train in experiments.items():

        print(f"\nRUNNING EXPERIMENT: {experiment_name.upper()}")
        print("-" * 55)

        model = build_xgboost_baseline(
            random_state=RANDOM_STATE,
        )

        start_time = time.perf_counter()

        model.fit(
            X_train,
            y_train,
            verbose=False,
        )

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_validation)

        metrics = calculate_regression_metrics(
            y_validation.to_numpy(),
            predictions,
        )

        experiment_results[experiment_name] = {
            "training_target": (
                "uncapped"
                if experiment_name == "uncapped"
                else f"capped_at_{RUL_CAP}"
            ),
            "training_time_seconds": float(training_time),
            "metrics": metrics,
        }

        report = pd.DataFrame(
            {
                "unit_id": validation_final["unit_id"],
                "actual_rul": y_validation,
                "predicted_rul": predictions,
                "error": predictions - y_validation.to_numpy(),
                "experiment": experiment_name,
            }
        )

        prediction_reports.append(report)

        print("Training time:", round(training_time, 4), "seconds")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.6f}")

        # Save both model versions.
        model_path = (
            ARTIFACT_DIR / f"xgboost_{experiment_name}.json"
        )
        model.save_model(str(model_path))

    # --------------------------------------------------
    # 6. Save comparison
    # --------------------------------------------------
    comparison = pd.concat(
        prediction_reports,
        ignore_index=True,
    )

    comparison_path = (
        ARTIFACT_DIR / "rul_capping_predictions.csv"
    )

    comparison.to_csv(comparison_path, index=False)

    results_path = (
        ARTIFACT_DIR / "rul_capping_comparison.json"
    )

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(experiment_results, file, indent=4)

    # --------------------------------------------------
    # 7. Display comparison
    # --------------------------------------------------
    comparison_table = pd.DataFrame(
        {
            name: result["metrics"]
            for name, result in experiment_results.items()
        }
    ).T

    print("\nFINAL EXPERIMENT COMPARISON")
    print("-" * 55)

    print(comparison_table.round(6))

    print("\nENGINE-LEVEL PREDICTION COMPARISON")
    print("-" * 55)

    print(
        comparison.sort_values(
            ["unit_id", "experiment"]
        ).round(2).to_string(index=False)
    )

    print("\nSAVED ARTIFACTS")
    print("-" * 55)

    print("Comparison:", results_path)
    print("Predictions:", comparison_path)


if __name__ == "__main__":
    main()
