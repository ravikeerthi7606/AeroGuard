
import pandas as pd
import pytest

from src.features.engineering import add_rolling_features


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2],
            "cycle": [1, 2, 3, 1, 2],
            "sensor_2": [10.0, 20.0, 30.0, 100.0, 200.0],
            "setting_1": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )


def test_rolling_mean(sample_data):
    result = add_rolling_features(
        sample_data,
        windows=(2,),
        sensor_columns=["sensor_2"],
    )

    assert result["sensor_2_roll_mean_2"].tolist() == [
        10.0, 15.0, 25.0, 100.0, 150.0
    ]


def test_rolling_std(sample_data):
    result = add_rolling_features(
        sample_data,
        windows=(2,),
        sensor_columns=["sensor_2"],
    )

    expected = [0.0, 5.0, 5.0, 0.0, 50.0]

    assert result["sensor_2_roll_std_2"].tolist() == pytest.approx(
        expected
    )


def test_rolling_features_do_not_mix_engines(sample_data):
    result = add_rolling_features(
        sample_data,
        windows=(2,),
        sensor_columns=["sensor_2"],
    )

    # Engine 2's first reading must not include engine 1's readings.
    engine_2_first = result[
        (result["unit_id"] == 2) & (result["cycle"] == 1)
    ].iloc[0]

    assert engine_2_first["sensor_2_roll_mean_2"] == 100.0


def test_future_observations_do_not_affect_past_features(sample_data):
    modified = sample_data.copy()

    # Change only the future reading for engine 1.
    modified.loc[
        (modified["unit_id"] == 1) & (modified["cycle"] == 3),
        "sensor_2",
    ] = 9999.0

    original_features = add_rolling_features(
        sample_data,
        windows=(2,),
        sensor_columns=["sensor_2"],
    )

    modified_features = add_rolling_features(
        modified,
        windows=(2,),
        sensor_columns=["sensor_2"],
    )

    # Features at cycles 1 and 2 must remain unchanged.
    for cycle in [1, 2]:
        original_value = original_features.loc[
            (original_features["unit_id"] == 1)
            & (original_features["cycle"] == cycle),
            "sensor_2_roll_mean_2",
        ].iloc[0]

        modified_value = modified_features.loc[
            (modified_features["unit_id"] == 1)
            & (modified_features["cycle"] == cycle),
            "sensor_2_roll_mean_2",
        ].iloc[0]

        assert original_value == modified_value


def test_original_row_order_is_preserved():
    df = pd.DataFrame(
        {
            "unit_id": [2, 1, 2, 1],
            "cycle": [2, 2, 1, 1],
            "sensor_2": [200.0, 20.0, 100.0, 10.0],
        }
    )

    result = add_rolling_features(
        df,
        windows=(2,),
        sensor_columns=["sensor_2"],
    )

    assert result[["unit_id", "cycle"]].values.tolist() == (
        df[["unit_id", "cycle"]].values.tolist()
    )


def test_input_dataframe_is_not_modified(sample_data):
    original = sample_data.copy(deep=True)

    add_rolling_features(
        sample_data,
        windows=(2,),
        sensor_columns=["sensor_2"],
    )

    pd.testing.assert_frame_equal(sample_data, original)


def test_missing_sensor_is_rejected(sample_data):
    with pytest.raises(ValueError, match="Missing sensor columns"):
        add_rolling_features(
            sample_data,
            sensor_columns=["sensor_99"],
        )


def test_invalid_window_is_rejected(sample_data):
    with pytest.raises(ValueError, match="positive integers"):
        add_rolling_features(
            sample_data,
            windows=(0,),
            sensor_columns=["sensor_2"],
        )
