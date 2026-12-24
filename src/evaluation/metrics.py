import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _validate_inputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert regression metric inputs."""

    try:
        actual = np.asarray(y_true, dtype=float)
        predicted = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Targets and predictions must be numeric.") from exc

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Targets and predictions must be one-dimensional.")

    if actual.size == 0 or predicted.size == 0:
        raise ValueError("Targets and predictions cannot be empty.")

    if actual.shape != predicted.shape:
        raise ValueError(
            "Targets and predictions must have the same length."
        )

    if not np.isfinite(actual).all():
        raise ValueError("Actual targets contain non-finite values.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain non-finite values.")

    if (actual < 0).any():
        raise ValueError("Actual RUL values cannot be negative.")

    return actual, predicted


def nasa_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Calculate the conventional NASA C-MAPSS asymmetric score.

    Negative error (underprediction): exp(-error / 13) - 1
    Positive error (overprediction):  exp(error / 10) - 1

    Lower scores are better.
    """

    actual, predicted = _validate_inputs(y_true, y_pred)

    errors = predicted - actual

    penalties = np.where(
        errors < 0,
        np.expm1(-errors / 13.0),
        np.expm1(errors / 10.0),
    )

    return float(np.sum(penalties))


def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate the AeroGuard baseline regression metrics."""

    actual, predicted = _validate_inputs(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    score = nasa_score(actual, predicted)
    bias = np.mean(predicted - actual)

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "nasa_score": float(score),
        "prediction_bias": float(bias),
    }
