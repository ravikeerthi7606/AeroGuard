
import pandas as pd
import pytest

from src.data.ingestion import (
    COLUMNS,
    load_cmapss_fd001,
    validate_cmapss_data,
)


def create_engine_data(engine_id: int, cycles: int) -> pd.DataFrame:
    """Create synthetic C-MAPSS-shaped data for testing."""

    rows = []

    for cycle in range(1, cycles + 1):
        rows.append(
            [engine_id, cycle, 0.1, 0.2, 0.3]
            + [100.0] * 21
        )

    return pd.DataFrame(rows, columns=COLUMNS)


def test_valid_cmapss_data():
    df = create_engine_data(engine_id=1, cycles=5)

    validate_cmapss_data(df, "Test")

    assert len(df) == 5


def test_duplicate_engine_cycle_is_rejected():
    df = create_engine_data(engine_id=1, cycles=3)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        validate_cmapss_data(df, "Test")


def test_invalid_cycle_order_is_rejected():
    df = create_engine_data(engine_id=1, cycles=3)
    df.loc[2, "cycle"] = 1

    with pytest.raises(ValueError, match="Duplicate|increasing"):
        validate_cmapss_data(df, "Test")


def test_missing_dataset_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cmapss_fd001(tmp_path)
