
import numpy as np
import pandas as pd

from pathlib import Path


INPUT_PATH = Path("artifacts/baseline_validation_predictions.csv")


def nasa_penalty(error: float) -> float:
    if error < 0:
        return float(np.expm1(-error / 13.0))

    return float(np.expm1(error / 10.0))


def main():
    report = pd.read_csv(INPUT_PATH)

    report["nasa_penalty"] = report["error"].apply(nasa_penalty)

    total_score = report["nasa_penalty"].sum()

    report["score_contribution_percent"] = (
        report["nasa_penalty"] / total_score * 100
    )

    report = report.sort_values(
        "nasa_penalty",
        ascending=False,
    )

    print("\nNASA SCORE CONTRIBUTION ANALYSIS")
    print("-" * 75)

    print(
        report[
            [
                "unit_id",
                "actual_rul",
                "predicted_rul",
                "error",
                "nasa_penalty",
                "score_contribution_percent",
            ]
        ].round(3).to_string(index=False)
    )

    print("\nTOP ENGINE CONTRIBUTIONS")
    print("-" * 50)

    for count in [1, 2, 3, 5]:
        contribution = (
            report.head(count)["nasa_penalty"].sum()
            / total_score
            * 100
        )

        print(f"Top {count} engines: {contribution:.2f}%")

    print("\nTOTAL NASA SCORE:", round(total_score, 6))


if __name__ == "__main__":
    main()
