
import pandas as pd
import pytest

from src.data.targets import add_test_rul, add_training_rul

def test_training_rul_generation():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2],
    })

    result = add_training_rul(df)

    assert result["RUL"].tolist() == [2, 1, 0, 1, 0]

def test_training_rul_cap():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1],
        "cycle": [1, 2, 3],
    })

    result = add_training_rul(df, rul_cap=1)

    assert result["RUL"].tolist() == [1, 1, 0]

def test_test_rul_generation():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2],
    })

    result = add_test_rul(df, final_rul=[10, 20])

    assert result["RUL"].tolist() == [12, 11, 10, 21, 20]

def test_test_rul_maps_labels_by_engine_id():
    df = pd.DataFrame({
        "unit_id": [2, 1, 2, 1],
        "cycle": [1, 1, 2, 2],
    })

    result = add_test_rul(df, final_rul=[10, 20])

    assert result["RUL"].tolist() == [21, 11, 20, 10]

def test_test_rul_cap():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1],
        "cycle": [1, 2, 3],
    })

    result = add_test_rul(df, final_rul=[10], rul_cap=5)

    assert result["RUL"].tolist() == [5, 5, 5]

def test_mismatched_test_rul_count():
    df = pd.DataFrame({
        "unit_id": [1, 1, 2, 2],
        "cycle": [1, 2, 1, 2],
    })

    with pytest.raises(ValueError, match="labels"):
        add_test_rul(df, final_rul=[10])

def test_negative_test_rul_is_rejected():
    df = pd.DataFrame({
        "unit_id": [1, 1],
        "cycle": [1, 2],
    })

    with pytest.raises(ValueError, match="negative"):
        add_test_rul(df, final_rul=[-1])

def test_training_input_is_not_modified():
    df = pd.DataFrame({
        "unit_id": [1, 1],
        "cycle": [1, 2],
    })

    original = df.copy()

    add_training_rul(df)

    pd.testing.assert_frame_equal(df, original)