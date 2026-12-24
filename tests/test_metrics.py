
import numpy as np
import pytest

from src.evaluation.metrics import (
    calculate_regression_metrics,
    nasa_score,
)


def test_perfect_predictions():
    actual = np.array([10, 20, 30])
    predicted = np.array([10, 20, 30])

    metrics = calculate_regression_metrics(actual, predicted)

    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["nasa_score"] == 0.0
    assert metrics["prediction_bias"] == 0.0


def test_rmse_and_mae():
    actual = np.array([10, 20, 30])
    predicted = np.array([12, 18, 33])

    metrics = calculate_regression_metrics(actual, predicted)

    assert metrics["rmse"] == pytest.approx(np.sqrt(17 / 3))
    assert metrics["mae"] == pytest.approx(7 / 3)


def test_prediction_bias():
    actual = np.array([10, 20, 30])
    predicted = np.array([12, 22, 32])

    metrics = calculate_regression_metrics(actual, predicted)

    assert metrics["prediction_bias"] == pytest.approx(2.0)


def test_nasa_score_underprediction_penalty():
    actual = np.array([100.0])
    predicted = np.array([90.0])

    expected = np.exp(10 / 13) - 1

    assert nasa_score(actual, predicted) == pytest.approx(expected)


def test_nasa_score_overprediction_penalty():
    actual = np.array([100.0])
    predicted = np.array([110.0])

    expected = np.exp(10 / 10) - 1

    assert nasa_score(actual, predicted) == pytest.approx(expected)


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        calculate_regression_metrics(
            np.array([10, 20]),
            np.array([10]),
        )


def test_non_finite_values_are_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        calculate_regression_metrics(
            np.array([10, np.nan]),
            np.array([10, 20]),
        )


def test_negative_actual_rul_is_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_regression_metrics(
            np.array([10, -1]),
            np.array([10, 20]),
        )


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_regression_metrics(
            np.array([]),
            np.array([]),
        )
