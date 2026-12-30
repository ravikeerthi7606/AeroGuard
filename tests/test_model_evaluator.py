
import numpy as np
import pytest

from src.evaluation.model_evaluator import evaluate_model


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "model.json"
    path.write_text('{"model": "test"}', encoding="utf-8")
    return path


def test_evaluate_model_returns_expected_sections(model_file):
    report = evaluate_model(
        y_true=np.array([10, 20, 30, 40]),
        y_pred=np.array([11, 19, 31, 39]),
        inference_times_ms=np.array([1, 2, 3, 4]),
        model_path=model_file,
    )

    assert "predictive_quality" in report
    assert "inference_performance" in report
    assert "resource_efficiency" in report
    assert "measurement_status" in report


def test_model_size_is_measured(model_file):
    report = evaluate_model(
        y_true=np.array([10, 20]),
        y_pred=np.array([11, 19]),
        inference_times_ms=np.array([1, 2]),
        model_path=model_file,
    )

    expected_size = model_file.stat().st_size / (1024 ** 2)

    assert report["resource_efficiency"]["model_size_mb"] == expected_size


def test_latency_metrics(model_file):
    report = evaluate_model(
        y_true=np.array([10, 20, 30, 40]),
        y_pred=np.array([10, 20, 30, 40]),
        inference_times_ms=np.array([1, 2, 3, 4]),
        model_path=model_file,
    )

    performance = report["inference_performance"]

    assert performance["mean_latency_ms"] == 2.5
    assert performance["p95_latency_ms"] == pytest.approx(3.85)
    assert performance["request_count"] == 4


def test_rejects_negative_latency(model_file):
    with pytest.raises(ValueError):
        evaluate_model(
            y_true=np.array([10, 20]),
            y_pred=np.array([10, 20]),
            inference_times_ms=np.array([1, -2]),
            model_path=model_file,
        )


def test_rejects_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_model(
            y_true=np.array([10, 20]),
            y_pred=np.array([10, 20]),
            inference_times_ms=np.array([1, 2]),
            model_path=tmp_path / "missing.json",
        )


def test_marks_unmeasured_metrics(model_file):
    report = evaluate_model(
        y_true=np.array([10, 20]),
        y_pred=np.array([10, 20]),
        inference_times_ms=np.array([1, 2]),
        model_path=model_file,
    )

    status = report["measurement_status"]

    assert status["memory_usage"] == "not_measured"
    assert status["reliability"] == "not_measured"
