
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

SEEDS = [11, 21, 42, 84, 101]
RUL_CAPS = [None, 100, 125, 150]


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Load and prepare features only once.
    train_df, _, _ = load_cmapss_fd001(DATA_DIR)

    train_df = add_training_rul(train_df)

    train_df = add_rolling_features(
        train_df,
        windows=(5, 10),
    )

    all_results = []

    total_start = time.perf_counter()

    for seed in SEEDS:
        print(f"\n{'=' * 60}")
        print(f"ENGINE SPLIT SEED: {seed}")
        print("=" * 60)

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

        y_train_uncapped = train_split["RUL"]
        y_validation = validation_final["RUL"]

        for cap in RUL_CAPS:
            experiment_name = (
                "uncapped" if cap is None else f"cap_{cap}"
            )

            y_train = (
                y_train_uncapped
                if cap is None
                else y_train_uncapped.clip(upper=cap)
            )

            model = build_xgboost_baseline(
                random_state=42,
            )

            model.fit(
                X_train,
                y_train,
                verbose=False,
            )

            predictions = model.predict(X_validation)

            metrics = calculate_regression_metrics(
                y_validation.to_numpy(),
                predictions,
            )

            result = {
                "seed": seed,
                "cap": experiment_name,
                "validation_engines": int(
                    validation_final["unit_id"].nunique()
                ),
                **metrics,
            }

            all_results.append(result)

            print(
                f"{experiment_name:12s} | "
                f"RMSE: {metrics['rmse']:8.3f} | "
                f"MAE: {metrics['mae']:8.3f} | "
                f"NASA: {metrics['nasa_score']:10.3f} | "
                f"Bias: {metrics['prediction_bias']:8.3f}"
            )

    total_time = time.perf_counter() - total_start

    results_df = pd.DataFrame(all_results)

    # Save individual split results.
    results_path = ARTIFACT_DIR / "rul_caps_multiseed_results.csv"
    results_df.to_csv(results_path, index=False)

    # Aggregate results across the five splits.
    metric_columns = [
        "rmse",
        "mae",
        "nasa_score",
        "prediction_bias",
    ]

    summary = results_df.groupby("cap")[metric_columns].agg(
        ["mean", "std"]
    )

    print("\n\nMULTI-SEED SUMMARY")
    print("=" * 80)
    print(summary.round(4).to_string())

    # Count how often each cap wins on each metric.
    print("\nSPLIT-LEVEL WINS")
    print("=" * 80)

    for metric in ["rmse", "mae", "nasa_score"]:
        winners = (
            results_df.loc[
                results_df.groupby("seed")[metric].idxmin(),
                "cap",
            ]
            .value_counts()
        )

        print(f"\n{metric}:")
        print(winners.to_string())

    # Save summary in JSON.
    summary_json = {}

    for cap, group in results_df.groupby("cap"):
        summary_json[cap] = {}

        for metric in metric_columns:
            summary_json[cap][metric] = {
                "mean": float(group[metric].mean()),
                "std": float(group[metric].std()),
            }

    summary_path = ARTIFACT_DIR / "rul_caps_multiseed_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary_json, file, indent=4)

    print("\nTOTAL EXPERIMENT TIME:", round(total_time, 2), "seconds")
    print("Individual results:", results_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
