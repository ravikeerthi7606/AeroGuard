
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"unit_id", "cycle"}


def add_rolling_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10),
    sensor_columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Add causal rolling mean and standard deviation features.

    Rolling calculations are performed independently for each engine,
    using only the current and previous observations.

    The input DataFrame is not modified.
    """

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df[["unit_id", "cycle"]].isnull().any().any():
        raise ValueError("Engine IDs and cycles cannot contain null values.")

    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records detected.")

    if not windows:
        raise ValueError("At least one rolling window is required.")

    if any(
        isinstance(window, bool)
        or not isinstance(window, int)
        or window <= 0
        for window in windows
    ):
        raise ValueError("Rolling windows must be positive integers.")

    if len(set(windows)) != len(windows):
        raise ValueError("Rolling windows must be unique.")

    if sensor_columns is None:
        sensor_columns = [
            column
            for column in df.columns
            if column.startswith("sensor_")
        ]

    if not sensor_columns:
        raise ValueError("No sensor columns were provided or detected.")

    missing_sensors = set(sensor_columns) - set(df.columns)
    if missing_sensors:
        raise ValueError(
            f"Missing sensor columns: {sorted(missing_sensors)}"
        )

    for column in sensor_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"{column} must be numeric.")

        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains non-finite values.")

    result = df.copy()
    result["_original_order"] = np.arange(len(result))

    # Sort chronologically within each engine.
    result = result.sort_values(
        ["unit_id", "cycle"],
        kind="stable",
    )

    # Calculate rolling statistics independently for each engine.
    for sensor in sensor_columns:
        grouped_sensor = result.groupby("unit_id")[sensor]

        for window in windows:
            result[f"{sensor}_roll_mean_{window}"] = (
                grouped_sensor.transform(
                    lambda values: values.rolling(
                        window=window,
                        min_periods=1,
                    ).mean()
                )
            )

            result[f"{sensor}_roll_std_{window}"] = (
                grouped_sensor.transform(
                    lambda values: values.rolling(
                        window=window,
                        min_periods=1,
                    ).std(ddof=0)
                )
            )

    # Restore the exact original row order and index.
    result = (
        result.sort_values("_original_order", kind="stable")
        .drop(columns="_original_order")
    )

    return result
