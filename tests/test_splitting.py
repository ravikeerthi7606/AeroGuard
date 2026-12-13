
import pandas as pd
import pytest

from src.data.splitting import split_by_engine


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "unit_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "cycle": [1, 2] * 5,
            "sensor_2": [
                10, 11, 20, 21, 30, 31, 40, 41, 50, 51
            ],
        }
    )


def test_train_and_validation_engines_are_disjoint(sample_data):
    train_df, validation_df = split_by_engine(
        sample_data,
        validation_size=0.4,
        random_state=42,
    )

    train_engines = set(train_df["unit_id"].unique())
    validation_engines = set(validation_df["unit_id"].unique())

    assert train_engines.isdisjoint(validation_engines)


def test_all_engines_are_preserved(sample_data):
    train_df, validation_df = split_by_engine(
        sample_data,
        validation_size=0.4,
        random_state=42,
    )

    original_engines = set(sample_data["unit_id"].unique())
    split_engines = (
        set(train_df["unit_id"].unique())
        | set(validation_df["unit_id"].unique())
    )

    assert original_engines == split_engines


def test_split_is_deterministic(sample_data):
    train_1, val_1 = split_by_engine(
        sample_data,
        validation_size=0.4,
        random_state=42,
    )

    train_2, val_2 = split_by_engine(
        sample_data,
        validation_size=0.4,
        random_state=42,
    )

    pd.testing.assert_frame_equal(train_1, train_2)
    pd.testing.assert_frame_equal(val_1, val_2)


def test_original_row_order_is_preserved(sample_data):
    train_df, validation_df = split_by_engine(
        sample_data,
        validation_size=0.4,
        random_state=42,
    )

    expected_train = sample_data[
        sample_data["unit_id"].isin(train_df["unit_id"].unique())
    ]

    expected_validation = sample_data[
        sample_data["unit_id"].isin(validation_df["unit_id"].unique())
    ]

    pd.testing.assert_frame_equal(
        train_df,
        expected_train,
    )

    pd.testing.assert_frame_equal(
        validation_df,
        expected_validation,
    )


def test_input_dataframe_is_not_modified(sample_data):
    original = sample_data.copy(deep=True)

    split_by_engine(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)


def test_missing_engine_column_is_rejected():
    df = pd.DataFrame({"cycle": [1, 2, 3]})

    with pytest.raises(ValueError, match="unit_id"):
        split_by_engine(df)


def test_invalid_validation_size_is_rejected(sample_data):
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_by_engine(sample_data, validation_size=1.0)


def test_single_engine_dataset_is_rejected():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1],
            "cycle": [1, 2, 3],
        }
    )

    with pytest.raises(ValueError, match="At least two"):
        split_by_engine(df)
