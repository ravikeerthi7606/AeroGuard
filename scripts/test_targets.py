
from src.data.ingestion import load_cmapss_fd001
from src.data.targets import add_test_rul, add_training_rul

DATA_DIR = "data/raw/CMAPSSData"

train_df, test_df, final_rul = load_cmapss_fd001(DATA_DIR)

train_with_rul = add_training_rul(train_df)

test_with_rul = add_test_rul(test_df, final_rul)

print("TRAINING RUL")
print(train_with_rul[["unit_id", "cycle", "RUL"]].head(10))

print("\nTEST RUL")
print(test_with_rul[["unit_id", "cycle", "RUL"]].head(10))

print("\nTRAINING RUL STATISTICS")
print(train_with_rul["RUL"].describe())

print("\nTEST RUL STATISTICS")
print(test_with_rul["RUL"].describe())

print("\nFINAL CYCLE VERIFICATION")

test_last_cycles = (
    test_with_rul.sort_values("cycle")
    .groupby("unit_id")
    .tail(1)
    .sort_values("unit_id")
)

print(
    test_last_cycles[["unit_id", "cycle", "RUL"]].head(10)
)

print("\nOriginal supplied test RUL labels:")
print(final_rul.head(10).to_list())