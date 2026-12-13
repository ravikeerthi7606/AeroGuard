
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_by_engine(
    df: pd.DataFrame,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a dataset into training and validation sets by engine ID.

    All observations from an engine are assigned to exactly one split.
    Original row order is preserved within each returned DataFrame.
    """

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if "unit_id" not in df.columns:
        raise ValueError("Dataset must contain a unit_id column.")

    if df["unit_id"].isnull().any():
        raise ValueError("Engine IDs cannot contain missing values.")

    if (
        isinstance(validation_size, bool)
        or not isinstance(validation_size, (int, float))
        or not 0 < validation_size < 1
    ):
        raise ValueError("validation_size must be between 0 and 1.")

    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, int)
    ):
        raise ValueError("random_state must be an integer.")

    unique_engines = df["unit_id"].nunique()

    if unique_engines < 2:
        raise ValueError(
            "At least two unique engines are required for splitting."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )

    train_indices, validation_indices = next(
        splitter.split(
            X=df,
            groups=df["unit_id"],
        )
    )

    train_df = df.iloc[train_indices].copy()
    validation_df = df.iloc[validation_indices].copy()

    return train_df, validation_df
