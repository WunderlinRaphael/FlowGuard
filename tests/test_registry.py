"""Tests for the promotion gate and the registry (SQLite MLflow store, no network)."""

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


class RaisingClient:
    def __init__(self, error):
        self.error = error

    def get_model_version_by_alias(self, name, alias):
        raise self.error


def test_no_alias_means_no_champion():
    error = MlflowException("alias not found", error_code=RESOURCE_DOES_NOT_EXIST)
    assert registry.champion_ratios(RaisingClient(error), ["a"]) is None


def test_sql_store_message_for_a_missing_alias_means_no_champion():
    message = "Registered model alias champion not found."
    error = MlflowException(message, error_code=INVALID_PARAMETER_VALUE)
    assert registry.champion_ratios(RaisingClient(error), ["a"]) is None


@pytest.mark.parametrize(
    "message, code",
    [
        ("server down", INTERNAL_ERROR),
        ("bad request", INVALID_PARAMETER_VALUE),
        ("Registered model alias other not found.", INVALID_PARAMETER_VALUE),
    ],
)
def test_other_errors_are_not_swallowed(message, code):
    with pytest.raises(MlflowException, match=message):
        registry.champion_ratios(RaisingClient(MlflowException(message, error_code=code)), ["a"])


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
