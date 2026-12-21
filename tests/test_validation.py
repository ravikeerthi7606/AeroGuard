
import pandas as pd
import pytest

from src.data.validation import truncate_validation_trajectories


@pytest.fixture
def complete_data():
    return pd.DataFrame(
        {
            "unit_id": [1] * 10 + [2] * 10,
            "cycle": list(range(1, 11)) * 2,
            "RUL": list(range(9, -1, -1)) * 2,
            "sensor_2": [100.0 + i for i in range(10)]
            + [200.0 + i for i in range(10)],
        }
    )


def test_trajectories_are_truncated(complete_data):
    result = truncate_validation_trajectories(
        complete_data,
        random_state=42,
    )

    observed_max = result.groupby("unit_id")["cycle"].max()
    original_max = complete_data.groupby("unit_id")["cycle"].max()

    assert (observed_max < original_max).all()


def test_all_engines_are_preserved(complete_data):
    result = truncate_validation_trajectories(complete_data)

    assert set(result["unit_id"]) == set(complete_data["unit_id"])


def test_cutoff_is_deterministic(complete_data):
    first = truncate_validation_trajectories(
        complete_data,
        random_state=42,
    )

    second = truncate_validation_trajectories(
        complete_data,
        random_state=42,
    )

    pd.testing.assert_frame_equal(first, second)


def test_final_observed_rul_is_correct(complete_data):
    result = truncate_validation_trajectories(
        complete_data,
        random_state=42,
    )

    final_rows = (
        result.sort_values("cycle")
        .groupby("unit_id")
        .tail(1)
    )

    for _, row in final_rows.iterrows():
        expected_rul = 10 - row["cycle"]
        assert row["RUL"] == expected_rul


def test_cutoff_stays_within_requested_range(complete_data):
    result = truncate_validation_trajectories(
        complete_data,
        cutoff_fraction_range=(0.5, 0.9),
        random_state=42,
    )

    observed_max = result.groupby("unit_id")["cycle"].max()

    for unit_id, cutoff in observed_max.items():
        assert 0.5 <= cutoff / 10 <= 0.9


def test_input_dataframe_is_not_modified(complete_data):
    original = complete_data.copy(deep=True)

    truncate_validation_trajectories(complete_data)

    pd.testing.assert_frame_equal(complete_data, original)


def test_missing_rul_column_is_rejected():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1],
            "cycle": [1, 2],
        }
    )

    with pytest.raises(ValueError, match="RUL"):
        truncate_validation_trajectories(df)


def test_invalid_cutoff_range_is_rejected(complete_data):
    with pytest.raises(ValueError, match="Cutoff fractions"):
        truncate_validation_trajectories(
            complete_data,
            cutoff_fraction_range=(0.9, 0.5),
        )
