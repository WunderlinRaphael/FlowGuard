"""Tests for the promotion gate and the registry (SQLite MLflow store, no network)."""

from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
)
from training_helpers import make_config, make_table

from flowguard.common.stations import load_stations, targets
from flowguard.training import ladder, registry
from flowguard.training.data import WEATHER, build_datasets
from flowguard.training.registry import MAX_STATION_WORSENING, should_promote

GOOD = {"a": 0.8, "b": 0.8, "c": 0.8}


@pytest.mark.parametrize(
    "candidate, champion, expected",
    [
        pytest.param(GOOD, None, True, id="first model is promoted"),
        pytest.param({"a": 0.8, "b": 1.0, "c": 0.8}, None, False, id="ratio 1 is not better"),
        pytest.param({"a": 0.8, "b": 1.2, "c": 0.8}, None, False, id="worse than persistence"),
        pytest.param({"a": 0.8, "b": float("nan"), "c": 0.8}, None, False, id="nan is rejected"),
        pytest.param(GOOD, GOOD, True, id="equal metrics are promoted"),
        pytest.param(
            {"a": 0.8 + 1e-12, "b": 0.8, "c": 0.8}, GOOD, True, id="mean worse by 1e-12 is promoted"
        ),
        pytest.param({"a": 0.9, "b": 0.9, "c": 0.9}, GOOD, False, id="worse mean is rejected"),
        pytest.param(
            {"a": 0.7, "b": 0.7, "c": 0.9}, GOOD, False, id="one station worse by 0.1 is rejected"
        ),
        pytest.param(
            {"a": 0.6, "b": 0.8, "c": 0.8 + MAX_STATION_WORSENING},
            GOOD,
            True,
            id="one station worse by exactly 0.05 is allowed",
        ),
        pytest.param(
            {"a": 0.5, "b": 0.5, "c": 0.9}, GOOD, False, id="better mean but one station too bad"
        ),
        pytest.param(
            {"a": 0.7, "b": 0.7, "c": 0.7}, GOOD, True, id="better everywhere is promoted"
        ),
    ],
)
def test_should_promote(candidate, champion, expected):
    decision, reason = should_promote(candidate, champion)
    assert decision is expected
    assert reason  # always explains itself


def test_reason_names_the_failing_station():
    _, reason = should_promote({"a": 0.8, "b": 1.1, "c": 0.8})
    assert "b" in reason


class StubClient:
    """Fails get_model_version_by_alias; get_registered_model returns aliases or fails."""

    def __init__(self, error, aliases=None, registry_error=None):
        self.error, self.aliases, self.registry_error = error, aliases or {}, registry_error

    def get_model_version_by_alias(self, name, alias):
        raise self.error

    def get_registered_model(self, name):
        if self.registry_error:
            raise self.registry_error
        return SimpleNamespace(aliases=self.aliases)


def error(code, message=""):
    return MlflowException(message, error_code=code)


@pytest.mark.parametrize(
    "client, expected_none",
    [
        pytest.param(StubClient(error(RESOURCE_DOES_NOT_EXIST)), True, id="model or alias missing"),
        pytest.param(
            StubClient(error(INVALID_PARAMETER_VALUE)), True, id="empty message, no alias"
        ),
        pytest.param(
            StubClient(error(INVALID_PARAMETER_VALUE), aliases={"other": "3"}),
            True,
            id="empty message, only another alias",
        ),
        pytest.param(
            StubClient(error(INVALID_PARAMETER_VALUE), aliases={"champion": "1"}),
            False,
            id="alias exists, so the error is real",
        ),
        pytest.param(
            StubClient(error(INVALID_PARAMETER_VALUE), registry_error=error(INTERNAL_ERROR)),
            False,
            id="registry lookup fails",
        ),
        pytest.param(StubClient(error(INTERNAL_ERROR, "server down")), False, id="internal error"),
    ],
)
def test_missing_champion(client, expected_none):
    if expected_none:
        assert registry.champion_ratios(client, ["a"]) is None
    else:
        with pytest.raises(MlflowException):
            registry.champion_ratios(client, ["a"])


@pytest.fixture(scope="module")
def trained():
    """A small fitted pooled model and validation inputs with the categorical station_id."""
    config, stations = make_config(), load_stations()
    datasets = build_datasets(make_table(config, stations), config, stations, WEATHER)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(ladder.LIGHTGBM_PARAMS, "n_estimators", 60)
        model = ladder.fit_lightgbm(datasets).extra["model"]
    return model, datasets.val.X.sample(200, random_state=0), [s.number for s in targets(stations)]


@pytest.fixture
def client(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    # The artifacts of a SQLite store would default to ./mlruns in the working folder.
    mlflow.set_experiment(experiment_id=mlflow.create_experiment("t", str(tmp_path / "artifacts")))
    return MlflowClient()


def log_candidate(model, X, ratios):
    """What train.log_run does for the registered model: ratio metrics and the model."""
    with mlflow.start_run():
        for station, ratio in ratios.items():
            mlflow.log_metric(f"ratio_{station}", ratio)
        info = mlflow.lightgbm.log_model(model, name="model", signature=False)
    return info.model_uri


def test_gate_sets_the_alias_only_on_yes(client, trained):
    model, X, _ = trained
    first = {"2087": 0.8, "2491": 0.8, "2056": 0.8}
    worse = {"2087": 0.9, "2491": 0.9, "2056": 0.9}

    v1 = registry.register_candidate(client, log_candidate(model, X, first), "abc", "v1")
    assert v1.run_id  # the version points to the run that holds the metrics
    assert registry.apply_gate(client, v1, first)[0] is True
    assert client.get_model_version_by_alias(registry.REGISTERED_MODEL, "champion").version == 1
    # champion_ratios reads the metrics of the run behind the alias.
    assert registry.champion_ratios(client, list(first)) == pytest.approx(first)

    v2 = registry.register_candidate(client, log_candidate(model, X, worse), "def", "v1")
    decision, reason = registry.apply_gate(client, v2, worse)
    assert decision is False
    assert client.get_model_version_by_alias(registry.REGISTERED_MODEL, "champion").version == 1

    tags1 = client.get_model_version(registry.REGISTERED_MODEL, "1").tags
    tags2 = client.get_model_version(registry.REGISTERED_MODEL, "2").tags
    assert tags1["git_commit"] == "abc" and tags1["gate_decision"] == "promoted"
    assert tags2["feature_version"] == "v1" and tags2["gate_decision"] == "rejected"
    assert tags2["gate_reason"] == reason


def test_champion_loads_by_alias_and_predicts_the_same(client, trained):
    model, X, _ = trained
    ratios = {"2087": 0.8, "2491": 0.8, "2056": 0.8}
    version = registry.register_candidate(client, log_candidate(model, X, ratios), "abc", "v1")
    registry.apply_gate(client, version, ratios)

    loaded = mlflow.lightgbm.load_model(f"models:/{registry.REGISTERED_MODEL}@champion")
    expected = model.predict(X)
    np.testing.assert_allclose(loaded.predict(X), expected)

    # The caller takes the column order from the model's feature names.
    ordered = X[list(loaded.feature_name_)]
    np.testing.assert_allclose(loaded.predict(ordered), expected)
