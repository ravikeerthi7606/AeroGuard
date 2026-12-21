
from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul
from src.data.splitting import split_by_engine
from src.data.validation import truncate_validation_trajectories
from src.features.engineering import add_rolling_features


DATA_DIR = "data/raw/CMAPSSData"

# Load the original dataset.
train_df, test_df, final_rul = load_cmapss_fd001(DATA_DIR)

# Generate training targets and rolling features.
train_df = add_training_rul(train_df)

train_df = add_rolling_features(
    train_df,
    windows=(5, 10),
)

# Split by engine.
train_split, validation_complete = split_by_engine(
    train_df,
    validation_size=0.2,
    random_state=42,
)

# Simulate incomplete validation trajectories.
validation_truncated = truncate_validation_trajectories(
    validation_complete,
    cutoff_fraction_range=(0.5, 0.9),
    random_state=42,
)

# Extract the final observed row for each validation engine.
validation_final = (
    validation_truncated.sort_values("cycle")
    .groupby("unit_id")
    .tail(1)
    .sort_values("unit_id")
)

# Compare complete and truncated trajectories.
original_max = (
    validation_complete.groupby("unit_id")["cycle"].max()
)

observed_max = (
    validation_truncated.groupby("unit_id")["cycle"].max()
)

print("\nVALIDATION TRUNCATION SUMMARY")
print("-" * 55)

print("Training engines:", train_split["unit_id"].nunique())
print("Validation engines:", validation_truncated["unit_id"].nunique())

print("Complete validation shape:", validation_complete.shape)
print("Truncated validation shape:", validation_truncated.shape)

print(
    "Engines with truncated trajectories:",
    (observed_max < original_max).sum(),
)

print("\nVALIDATION PREDICTION POINTS")
print("-" * 55)

print(
    validation_final[
        ["unit_id", "cycle", "RUL"]
    ].to_string(index=False)
)

print("\nCUTOFF FRACTION SUMMARY")
print("-" * 55)

cutoff_fractions = observed_max / original_max

print(cutoff_fractions.describe())

print("\nOFFICIAL TEST DATA")
print("-" * 55)

print("Test engines:", test_df["unit_id"].nunique())
print("Official test RUL labels:", len(final_rul))

print("\nVALIDATION SIMULATION COMPLETED")
