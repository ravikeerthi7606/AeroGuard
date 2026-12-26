import csv
import json
from pathlib import Path

import mlflow

from src.tracking.mlflow_tracker import configure_mlflow


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MODELS = ROOT / "models"

EXPERIMENT_NAME = "AeroGuard-Model-Development"

METRIC_KEYS = {
    "rmse",
    "mae",
    "nasa_score",
    "prediction_bias",
    "training_time_seconds",
    "inference_time_seconds",
    "validation_inference_time_seconds",
    "mean_inference_time_ms",
}

CSV_EXPERIMENTS = {
    "rul_caps_multiseed_results.csv": "RUL-Cap-Multiseed",
    "model_family_results.csv": "Model-Family-Comparison",
    "xgboost_hyperparameter_results.csv": "Hyperparameter-Optimization",
    "experiment_006_results.csv": "Learning-Rate-Tree-Count",
    "experiment_007_cutoff_sensitivity.csv": "Cutoff-Sensitivity",
    "experiment_008_rul_cap_sensitivity.csv": "RUL-Cap-Sensitivity",
}


def log_metrics_and_metadata(data):
    metrics = {}
    params = {}
    tags = {}

    for key, value in data.items():
        if value is None or value == "":
            continue

        try:
            numeric_value = float(value)
            is_numeric = True
        except (ValueError, TypeError):
            numeric_value = None
            is_numeric = False

        if key in METRIC_KEYS and is_numeric:
            metrics[key] = numeric_value
        elif is_numeric:
            params[key] = str(value)
        else:
            tags[key] = str(value)

    if params:
        mlflow.log_params(params)

    if metrics:
        mlflow.log_metrics(metrics)

    if tags:
        mlflow.set_tags(tags)


def log_csv_experiment(filename, experiment_type):
    path = ARTIFACTS / filename

    if not path.exists():
        print(f"Skipping missing file: {filename}")
        return

    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    print(f"\nImporting {filename}: {len(rows)} rows")

    for index, row in enumerate(rows, start=1):
        run_name = f"{experiment_type}-{index:03d}"

        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({
                "experiment_type": experiment_type,
                "source_file": filename,
                "source": "historical_experiment",
                "evaluation_scope": "validation",
            })

            log_metrics_and_metadata(row)

    print(f"Imported {len(rows)} runs from {filename}")


def log_json_run(filename, run_name, evaluation_scope):
    path = ARTIFACTS / filename

    if not path.exists():
        print(f"Skipping missing file: {filename}")
        return

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({
            "source_file": filename,
            "source": "historical_experiment",
            "evaluation_scope": evaluation_scope,
        })

        if "parameters" in data:
            log_metrics_and_metadata(data["parameters"])

        if "metrics" in data:
            log_metrics_and_metadata(data["metrics"])

        metadata = {
            key: value
            for key, value in data.items()
            if key not in {"parameters", "metrics"}
        }

        log_metrics_and_metadata(metadata)

        mlflow.log_artifact(str(path))


def log_rul_comparison():
    path = ARTIFACTS / "rul_capping_comparison.json"

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    for configuration, result in data.items():
        with mlflow.start_run(
            run_name=f"RUL-Capping-{configuration}"
        ):
            mlflow.set_tags({
                "experiment_type": "RUL-Capping",
                "source_file": path.name,
                "evaluation_scope": "validation",
                "target_configuration": configuration,
            })

            log_metrics_and_metadata(result)


def log_all_source_artifacts():
    with mlflow.start_run(run_name="Historical-Artifact-Archive"):
        mlflow.set_tags({
            "run_type": "artifact_archive",
            "source": "existing_project_outputs",
        })

        for directory in [ARTIFACTS, MODELS]:
            for path in directory.iterdir():
                if path.is_file():
                    mlflow.log_artifact(str(path))

        print("Existing artifacts and model files uploaded.")


def main():
    configure_mlflow(EXPERIMENT_NAME)

    print("Connected to MLflow:")
    print(mlflow.get_tracking_uri())

    # Baseline
    log_json_run(
        "baseline_metrics.json",
        "Baseline-XGBoost",
        "validation",
    )

    # Best hyperparameter configuration
    log_json_run(
        "best_xgboost_configuration.json",
        "Best-XGBoost-Configuration",
        "validation",
    )

    # RUL cap comparison
    log_rul_comparison()

    # Seed-level experiments
    for filename, experiment_type in CSV_EXPERIMENTS.items():
        log_csv_experiment(filename, experiment_type)

    # Final official test evaluation: never use for tuning.
    log_json_run(
        "experiment_009_test_metrics.json",
        "Official-Test-Evaluation-Experiment-009",
        "official_test_frozen",
    )

    # Preserve existing files
    log_all_source_artifacts()

    print("\nMLflow historical experiment import completed.")


if __name__ == "__main__":
    main()
