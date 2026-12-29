"""Verify the shared tracking policy without touching the network or a database."""
from unittest.mock import Mock

import pytest

import tracking


@pytest.mark.parametrize("value,expected", [
    (None, "http://127.0.0.1:5050"),
    ("   ", "http://127.0.0.1:5050"),
    ("http://127.0.0.1:5051", "http://127.0.0.1:5051"),
])
def test_tracking_destination(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", value)
    client = Mock()
    monkeypatch.setattr(tracking, "mlflow", client)

    tracking.configure_tracking("example")

    client.set_tracking_uri.assert_called_once_with(expected)
    client.set_experiment.assert_called_once_with("example")
    client.langchain.autolog.assert_called_once_with(log_traces=True)


def test_server_failure_does_not_redirect_to_sqlite(monkeypatch):
    client = Mock()
    client.set_experiment.side_effect = ConnectionError("server unavailable")
    monkeypatch.setattr(tracking, "mlflow", client)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(ConnectionError):
        tracking.configure_tracking("example")
    client.set_tracking_uri.assert_called_once_with("http://127.0.0.1:5050")
