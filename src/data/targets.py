
from collections.abc import Sequence

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"unit_id", "cycle"}


def _validate_target_input(df: pd.DataFrame) -> None:
    """Validate the columns required for RUL target generation."""

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Engine IDs and cycles cannot contain missing values.")

    for column in REQUIRED_COLUMNS:
        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains non-finite values.")

        if not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{column} must contain integer values.")

    if (df["unit_id"] <= 0).any():
        raise ValueError("Engine IDs must be positive.")

    if (df["cycle"] <= 0).any():
        raise ValueError("Cycle values must be positive.")

    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records detected.")


def _validate_rul_cap(rul_cap: int | None) -> None:
    if rul_cap is None:
        return

    if isinstance(rul_cap, bool) or not isinstance(rul_cap, int):
        raise ValueError("RUL cap must be a positive integer or None.")

    if rul_cap <= 0:
        raise ValueError("RUL cap must be greater than zero.")


def _apply_rul_cap(
    rul: pd.Series,
    rul_cap: int | None,
) -> pd.Series:
    if rul_cap is not None:
        return rul.clip(upper=rul_cap)

    return rul


def add_training_rul(
    df: pd.DataFrame,
    rul_cap: int | None = None,
) -> pd.DataFrame:
    """
    Generate RUL targets for complete training engine trajectories.

    RUL = maximum engine cycle - current cycle.

    The input DataFrame is not modified.
    """

    _validate_target_input(df)
    _validate_rul_cap(rul_cap)

    result = df.copy()

    max_cycles = result.groupby("unit_id")["cycle"].transform("max")

    result["RUL"] = max_cycles - result["cycle"]
    result["RUL"] = _apply_rul_cap(result["RUL"], rul_cap)

    return result


def add_test_rul(
    df: pd.DataFrame,
    final_rul: Sequence[int] | pd.Series | np.ndarray,
    rul_cap: int | None = None,
) -> pd.DataFrame:
    """
    Reconstruct RUL targets for truncated test engine trajectories.

    final_rul must follow the official C-MAPSS test-engine order:
    ascending engine ID.

    RUL at cycle t =
        supplied final-cycle RUL + final observed cycle - t.

    The input DataFrame is not modified.
    """

    _validate_target_input(df)
    _validate_rul_cap(rul_cap)

    rul_values = np.asarray(final_rul)

    if rul_values.ndim != 1:
        raise ValueError("Final RUL labels must be one-dimensional.")

    try:
        rul_values = rul_values.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Final RUL labels must be numeric.") from exc

    if not np.isfinite(rul_values).all():
        raise ValueError("Final RUL labels contain non-finite values.")

    if (rul_values < 0).any():
        raise ValueError("Final RUL labels cannot be negative.")

    if not np.equal(rul_values, np.floor(rul_values)).all():
        raise ValueError("Final RUL labels must be integers.")

    engine_ids = np.sort(df["unit_id"].unique())

    if len(engine_ids) != len(rul_values):
        raise ValueError(
            f"Found {len(engine_ids)} test engines but "
            f"{len(rul_values)} final RUL labels."
        )

    rul_by_engine = pd.Series(
        rul_values.astype(int),
        index=engine_ids,
    )

    result = df.copy()

    final_cycles = result.groupby("unit_id")["cycle"].transform("max")
    remaining_at_final_cycle = result["unit_id"].map(rul_by_engine)

    result["RUL"] = (
        remaining_at_final_cycle + final_cycles - result["cycle"]
    )

    result["RUL"] = _apply_rul_cap(result["RUL"], rul_cap)

    return result
