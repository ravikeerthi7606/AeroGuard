
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"unit_id", "cycle", "RUL"}


def truncate_validation_trajectories(
    df: pd.DataFrame,
    cutoff_fraction_range: tuple[float, float] = (0.5, 0.9),
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Simulate incomplete engine trajectories for validation.

    Each engine is truncated at a reproducible randomly selected
    fraction of its complete lifetime.

    RUL labels are retained from the complete trajectory. Therefore,
    the RUL at the final observed cycle is the ground-truth RUL
    at the simulated prediction point.

    The input DataFrame is not modified.
    """

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Required columns cannot contain missing values.")

    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records detected.")

    if not isinstance(cutoff_fraction_range, tuple) or len(
        cutoff_fraction_range
    ) != 2:
        raise ValueError(
            "cutoff_fraction_range must be a tuple of two values."
        )

    lower, upper = cutoff_fraction_range

    if (
        isinstance(lower, bool)
        or isinstance(upper, bool)
        or not isinstance(lower, (int, float))
        or not isinstance(upper, (int, float))
        or not 0 < lower < upper < 1
    ):
        raise ValueError(
            "Cutoff fractions must satisfy 0 < lower < upper < 1."
        )

    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, int)
    ):
        raise ValueError("random_state must be an integer.")

    for column in ["unit_id", "cycle", "RUL"]:
        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains non-finite values.")

    if (df["cycle"] <= 0).any():
        raise ValueError("Cycle values must be positive.")

    if (df["RUL"] < 0).any():
        raise ValueError("RUL values cannot be negative.")

    max_cycles = df.groupby("unit_id")["cycle"].max()

    if (max_cycles < 2).any():
        raise ValueError(
            "Every engine must have at least two observed cycles."
        )

    rng = np.random.default_rng(random_state)

    cutoff_cycles = {}

    for unit_id, max_cycle in max_cycles.items():
        fraction = rng.uniform(lower, upper)

        cutoff = int(np.floor(max_cycle * fraction))
        cutoff = max(1, min(cutoff, int(max_cycle) - 1))

        cutoff_cycles[unit_id] = cutoff

    result = df[
        df.apply(
            lambda row: row["cycle"] <= cutoff_cycles[row["unit_id"]],
            axis=1,
        )
    ].copy()

    return result
