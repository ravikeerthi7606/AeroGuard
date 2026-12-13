
from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul, add_test_rul
from src.features.engineering import add_rolling_features


DATA_DIR = "data/raw/CMAPSSData"

# Load raw data and official test labels.
train_df, test_df, final_rul = load_cmapss_fd001(DATA_DIR)

# Generate RUL targets.
train_df = add_training_rul(train_df)
test_df = add_test_rul(test_df, final_rul)

# Generate rolling features for all 21 sensors.
train_features = add_rolling_features(
    train_df,
    windows=(5, 10),
)

test_features = add_rolling_features(
    test_df,
    windows=(5, 10),
)

# Identify generated rolling features.
rolling_columns = [
    column
    for column in train_features.columns
    if "_roll_" in column
]

print("\nFEATURE ENGINEERING SUMMARY")
print("-" * 50)

print(f"Training shape: {train_features.shape}")
print(f"Test shape: {test_features.shape}")
print(f"Original sensor count: 21")
print(f"Rolling feature count: {len(rolling_columns)}")
print(f"Total feature columns: {len(train_features.columns)}")

print("\nMISSING VALUE CHECK")
print("-" * 50)

print("Training missing values:", train_features.isnull().sum().sum())
print("Test missing values:", test_features.isnull().sum().sum())

print("\nFEATURE PREVIEW")
print("-" * 50)

preview_columns = [
    "unit_id",
    "cycle",
    "sensor_2",
    "sensor_2_roll_mean_5",
    "sensor_2_roll_std_5",
    "sensor_2_roll_mean_10",
    "sensor_2_roll_std_10",
    "RUL",
]

print(train_features[preview_columns].head(10))

print("\nDATA TYPE CHECK")
print("-" * 50)

print(train_features[rolling_columns].dtypes.value_counts())

print("\nENGINE ISOLATION CHECK")
print("-" * 50)

print(
    train_features.groupby("unit_id")[
        "sensor_2_roll_mean_5"
    ].count().head()
)

print("\nFEATURE ENGINEERING COMPLETED")
