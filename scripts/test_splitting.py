
from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_training_rul
from src.features.engineering import add_rolling_features
from src.data.splitting import split_by_engine


DATA_DIR = "data/raw/CMAPSSData"

train_df, test_df, final_rul = load_cmapss_fd001(DATA_DIR)

train_df = add_training_rul(train_df)

train_df = add_rolling_features(
    train_df,
    windows=(5, 10),
)

train_split, validation_split = split_by_engine(
    train_df,
    validation_size=0.2,
    random_state=42,
)

train_engines = set(train_split["unit_id"].unique())
validation_engines = set(validation_split["unit_id"].unique())

print("\nENGINE-LEVEL SPLIT SUMMARY")
print("-" * 50)

print("Training shape:", train_split.shape)
print("Validation shape:", validation_split.shape)

print("Training engines:", len(train_engines))
print("Validation engines:", len(validation_engines))

print(
    "Engine overlap:",
    len(train_engines.intersection(validation_engines)),
)

print("\nTRAINING RUL DISTRIBUTION")
print(train_split["RUL"].describe())

print("\nVALIDATION RUL DISTRIBUTION")
print(validation_split["RUL"].describe())

print("\nOFFICIAL TEST DATA")
print("Test engines:", test_df["unit_id"].nunique())
print("Test shape:", test_df.shape)

print("\nSPLITTING COMPLETED")
