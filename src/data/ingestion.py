
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]


def validate_cmapss_data(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Validate the structure and basic integrity of a C-MAPSS dataset."""

    if df.empty:
        raise ValueError(f"{dataset_name} dataset is empty.")

    if list(df.columns) != COLUMNS:
        raise ValueError(
            f"{dataset_name}: Invalid column schema. "
            f"Expected {len(COLUMNS)} columns."
        )

    if df.isnull().any().any():
        raise ValueError(f"{dataset_name}: Missing values detected.")

    numeric = df.to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise ValueError(f"{dataset_name}: Non-finite values detected.")

    for column in ("unit_id", "cycle"):
        if not np.equal(df[column] % 1, 0).all():
            raise ValueError(
                f"{dataset_name}: {column} must contain integers."
            )

    if (df["unit_id"] <= 0).any():
        raise ValueError(f"{dataset_name}: Invalid engine IDs.")

    if (df["cycle"] <= 0).any():
        raise ValueError(f"{dataset_name}: Invalid cycle values.")

    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError(
            f"{dataset_name}: Duplicate engine-cycle records found."
        )

    cycle_differences = (
        df.groupby("unit_id", sort=False)["cycle"].diff().dropna()
    )

    if (cycle_differences <= 0).any():
        raise ValueError(
            f"{dataset_name}: Engine cycles are not strictly increasing."
        )


def load_cmapss_fd001(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Load NASA C-MAPSS FD001 training, test, and RUL files.

    Returns:
        train_df: Training observations.
        test_df: Test observations.
        rul: One final-cycle RUL label per test engine.
    """

    data_dir = Path(data_dir)

    train_path = data_dir / "train_FD001.txt"
    test_path = data_dir / "test_FD001.txt"
    rul_path = data_dir / "RUL_FD001.txt"

    for path in (train_path, test_path, rul_path):
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

    train_df = pd.read_csv(
        train_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
        engine="python",
    )

    test_df = pd.read_csv(
        test_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
        engine="python",
    )

    rul_df = pd.read_csv(
        rul_path,
        sep=r"\s+",
        header=None,
        names=["RUL"],
        engine="python",
    )

    validate_cmapss_data(train_df, "Training")
    validate_cmapss_data(test_df, "Test")

    if rul_df.empty or rul_df.isnull().any().any():
        raise ValueError("Test RUL labels are empty or contain missing values.")

    rul_values = rul_df["RUL"].to_numpy(dtype=float)

    if not np.isfinite(rul_values).all():
        raise ValueError("Test RUL labels contain non-finite values.")

    if (rul_values < 0).any():
        raise ValueError("Test RUL labels cannot be negative.")

    test_engine_count = test_df["unit_id"].nunique()

    if len(rul_df) != test_engine_count:
        raise ValueError(
            f"RUL label count ({len(rul_df)}) does not match "
            f"test engine count ({test_engine_count})."
        )

    return train_df, test_df, rul_df["RUL"]
