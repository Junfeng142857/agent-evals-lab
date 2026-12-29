"""Share one MLflow tracking server across the lab's working directories."""
import os

import mlflow

DEFAULT_TRACKING_URI = "http://127.0.0.1:5050"


def configure_tracking(experiment):
    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip() or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    mlflow.langchain.autolog(log_traces=True)
