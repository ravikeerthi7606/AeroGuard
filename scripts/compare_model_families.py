
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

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
RUL_CAP = 100


def build_random_forest():
    return RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=1.0,
        random_state=42,
        n_jobs=-1,
    )


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, _, _ = load_cmapss_fd001(DATA_DIR)

    train_df = add_training_rul(train_df)

    train_df = add_rolling_features(
        train_df,
        windows=(5, 10),
    )

    results = []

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

        y_train = train_split["RUL"].clip(upper=RUL_CAP)
        y_validation = validation_final["RUL"]

        models = {
            "random_forest": build_random_forest(),
            "xgboost": build_xgboost_baseline(),
        }

        for model_name, model in models.items():
            start = time.perf_counter()

            model.fit(X_train, y_train)

            training_time = time.perf_counter() - start

            predictions = model.predict(X_validation)

            metrics = calculate_regression_metrics(
                y_validation.to_numpy(),
                predictions,
            )

            result = {
                "seed": seed,
                "model": model_name,
                "training_time_seconds": training_time,
                **metrics,
            }

            results.append(result)

            print(
                f"{model_name:15s} | "
                f"RMSE: {metrics['rmse']:8.3f} | "
                f"MAE: {metrics['mae']:8.3f} | "
                f"NASA: {metrics['nasa_score']:10.3f} | "
                f"Bias: {metrics['prediction_bias']:8.3f} | "
                f"Training: {training_time:.3f}s"
            )

    results_df = pd.DataFrame(results)

    results_path = (
        ARTIFACT_DIR / "model_family_results.csv"
    )

    results_df.to_csv(results_path, index=False)

    metric_columns = [
        "rmse",
        "mae",
        "nasa_score",
        "prediction_bias",
        "training_time_seconds",
    ]

    summary = results_df.groupby("model")[metric_columns].agg(
        ["mean", "std"]
    )

    print("\nMODEL FAMILY COMPARISON")
    print("=" * 80)
    print(summary.round(4).to_string())

    print("\nSPLIT-LEVEL WINS")
    print("=" * 80)

    for metric in ["rmse", "mae", "nasa_score"]:
        winners = (
            results_df.loc[
                results_df.groupby("seed")[metric].idxmin(),
                "model",
            ]
            .value_counts()
        )

        print(f"\n{metric}:")
        print(winners.to_string())

    print("\nSaved:", results_path)


if __name__ == "__main__":
    main()
