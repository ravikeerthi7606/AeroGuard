
import numpy as np
import pandas as pd

PREDICTIONS_PATH = (
    "artifacts/experiment_009_test_predictions.csv"
)

df = pd.read_csv(PREDICTIONS_PATH)

# Error convention:
# Positive = overprediction
# Negative = underprediction
df["error"] = df["predicted_rul"] - df["actual_rul"]

df["absolute_error"] = df["error"].abs()

# Reproduce the NASA asymmetric scoring function.
df["nasa_contribution"] = np.where(
    df["error"] < 0,
    np.expm1(-df["error"] / 13),
    np.expm1(df["error"] / 10),
)

total_score = df["nasa_contribution"].sum()

df["score_contribution_percent"] = (
    df["nasa_contribution"] / total_score * 100
)

df = df.sort_values(
    "nasa_contribution",
    ascending=False,
)

print("\nOFFICIAL TEST ERROR DIAGNOSTICS")
print("=" * 75)

print("Engines:", len(df))
print("Total NASA score:", round(total_score, 6))
print("RMSE:", round(np.sqrt((df["error"] ** 2).mean()), 4))
print("MAE:", round(df["absolute_error"].mean(), 4))
print("Mean bias:", round(df["error"].mean(), 4))

under = df[df["error"] < 0]
over = df[df["error"] > 0]

print("\nERROR DIRECTION")
print("=" * 75)
print("Underpredictions:", len(under))
print("Overpredictions:", len(over))
print("Exact predictions:", len(df) - len(under) - len(over))

print("\nTOP 10 NASA SCORE CONTRIBUTORS")
print("=" * 75)

columns = [
    "unit_id",
    "actual_rul",
    "predicted_rul",
    "error",
    "nasa_contribution",
    "score_contribution_percent",
]

print(df[columns].head(10).round(4).to_string(index=False))

print("\nCUMULATIVE SCORE CONTRIBUTION")
print("=" * 75)

for count in [1, 3, 5, 10, 20]:
    percentage = (
        df.head(count)["nasa_contribution"].sum()
        / total_score * 100
    )

    print(f"Top {count:2d} engines: {percentage:.2f}%")

print("\nERROR DISTRIBUTION")
print("=" * 75)

print(
    df["error"].describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95]
    ).round(3)
)

output_path = (
    "artifacts/experiment_010_error_attribution.csv"
)

df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
