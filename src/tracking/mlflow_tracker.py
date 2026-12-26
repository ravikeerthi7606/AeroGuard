from pathlib import Path

import mlflow
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "mlflow.yaml"


def load_tracking_config():
    """Load MLflow configuration."""

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"MLflow configuration not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config or "tracking" not in config:
        raise ValueError("Invalid MLflow configuration.")

    return config["tracking"]


def configure_mlflow(experiment_name=None):
    """Connect AeroGuard to the MLflow tracking server."""

    config = load_tracking_config()

    tracking_uri = config["uri"]
    experiment_name = (
        experiment_name or config["experiment_name"]
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    return {
        "tracking_uri": mlflow.get_tracking_uri(),
        "experiment_name": experiment_name,
    }
