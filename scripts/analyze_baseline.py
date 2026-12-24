
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul
from src.data.splitting import split_by_engine
from src.data.validation import truncate_validation_trajectories
from src.features.engineering import add_rolling_features


DATA_DIR = "data/raw/CMAPSSData"
MODEL_PATH = "models/xgboost_baseline.json"
OUTPUT_PATH = Path("artifacts/baseline_validation_predictions.csv")

RANDOM_STATE = 42


def main():
    # Reproduce the exact baseline data preparation.
    train_df, _, _ = load_cmapss_fd001(DATA_DIR)

    train_df = add_training_rul(train_df)
    train_df = add_rolling_features(train_df, windows=(5, 10))

    _, validation_complete = split_by_engine(
        train_df,
        validation_size=0.2,
        random_state=RANDOM_STATE,
    )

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

    # Keep the same feature selection used during training.
    excluded_columns = {"unit_id", "RUL"}

    feature_columns = [
        column
        for column in validation_final.columns
        if column not in excluded_columns
    ]

    X_validation = validation_final[feature_columns]
    y_actual = validation_final["RUL"]

    # Load the trained model.
    model = XGBRegressor()
    model.load_model(MODEL_PATH)

    predictions = model.predict(X_validation)

    # Build per-engine error report.
    report = pd.DataFrame(
        {
            "unit_id": validation_final["unit_id"],
            "cycle": validation_final["cycle"],
            "actual_rul": y_actual,
            "predicted_rul": predictions,
        }
    )

    report["error"] = (
        report["predicted_rul"] - report["actual_rul"]
    )

    report["absolute_error"] = report["error"].abs()

    report["prediction_direction"] = report["error"].apply(
        lambda error: (
            "overprediction"
            if error > 0
            else "underprediction"
            if error < 0
            else "exact"
        )
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_PATH, index=False)

    print("\nPER-ENGINE VALIDATION PREDICTIONS")
    print("-" * 75)

    print(
        report.round(2).to_string(index=False)
    )

    print("\nERROR SUMMARY")
    print("-" * 50)

    print("Overpredictions:", (report["error"] > 0).sum())
    print("Underpredictions:", (report["error"] < 0).sum())
    print("Exact predictions:", (report["error"] == 0).sum())

    print(
        "Mean signed error:",
        round(report["error"].mean(), 4),
    )

    print(
        "Mean absolute error:",
        round(report["absolute_error"].mean(), 4),
    )

    print("\nFIVE LARGEST ERRORS")
    print("-" * 50)

    worst = report.nlargest(5, "absolute_error")

    print(
        worst[
            [
                "unit_id",
                "actual_rul",
                "predicted_rul",
                "error",
                "absolute_error",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nSaved report:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
