from src.data.ingestion import load_cmapss_fd001

DATA_DIR = "data/raw/CMAPSSData"

train_df, test_df, rul = load_cmapss_fd001(DATA_DIR)

print("Training shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("RUL shape:", rul.shape)

print("\nTraining engines:", train_df["unit_id"].nunique())
print("Test engines:", test_df["unit_id"].nunique())

print("\nTraining preview:")
print(train_df.head())

print("\nTest preview:")
print(test_df.head())

print("\nRUL preview:")
print(rul.head())