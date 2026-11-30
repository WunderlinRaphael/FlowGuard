"""Tests for the one-off test scoring (synthetic data, SQLite MLflow store, no network)."""

import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import SimpleNamespace

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from training_helpers import make_config, make_table, write_store

from flowguard.common.split import TEST, TRAIN, assign_segments
from flowguard.common.stations import load_stations
from flowguard.training import ladder, registry, score_test
from flowguard.training.data import WEATHER, build_datasets, build_segment, read_feature_table

MANIFEST = {
    "feature_version": "v1",
    "built_at": "2026-07-02T00:00:00Z",
    "code_version": "test",
    "newest_fetched_at": {"bafu": "2026-07-01T00:00:00Z", "weather": "2026-07-01T00:00:00Z"},
}


@pytest.fixture(scope="module")
def config():
    # The synthetic table runs to 1 July, so the test segment ends earlier: there are rows after it.
    base = make_config()
    split = replace(base.split, test_end=datetime(2026, 6, 25, tzinfo=UTC))
    return replace(base, split=split)


@pytest.fixture(scope="module")
def stations():
    return load_stations()


@pytest.fixture(scope="module")
def table(config, stations):
    return make_table(config, stations)


@pytest.fixture(scope="module")
def model(config, stations, table):
    datasets = build_datasets(table, config, stations, WEATHER)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(ladder.LIGHTGBM_PARAMS, "n_estimators", 60)
        return ladder.fit_lightgbm(datasets).extra["model"]


@pytest.fixture
def env(tmp_path, monkeypatch, config, stations, table, model):
    """A store with the test rows, a registered champion and the module pointed at them."""
    write_store(tmp_path / "store", table, config, stations)
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    for name in ("training", score_test.EXPERIMENT):
        mlflow.create_experiment(name, str(tmp_path / f"artifacts_{name}"))
    mlflow.set_experiment("training")
    with mlflow.start_run() as run:
        mlflow.set_tags({"git_commit": "abc123", "feature_version": "v1"})
        mlflow.log_dict(MANIFEST, "_manifest.json")
        info = mlflow.lightgbm.log_model(model, name="model", signature=False)
    version = mlflow.register_model(info.model_uri, registry.REGISTERED_MODEL)
    MlflowClient().set_registered_model_alias(
        registry.REGISTERED_MODEL, registry.ALIAS, version.version
    )

    result = tmp_path / "ms3_test_result.md"
    monkeypatch.setattr(score_test, "RESULT_PATH", result)
    monkeypatch.setattr(score_test, "load_pipeline_config", lambda: config)
    monkeypatch.setattr(score_test, "git_info", lambda: ("deadbeef", False))
    return SimpleNamespace(
        args=["--store", str(tmp_path / "store")], result=result, run_id=run.info.run_id
    )


def keys(dataset):
    return set(zip(dataset.station_id, dataset.t, strict=True))


def test_training_reader_still_cuts_at_val_end(tmp_path, table, config, stations):
    write_store(tmp_path, table, config, stations)
    loaded, _ = read_feature_table(tmp_path, config, stations)
    assert loaded["t"].max() < config.split.val_end
    assert len(loaded) == (table["t"] < config.split.val_end).sum()


def test_test_reader_includes_rows_up_to_the_test_end_and_none_after(
    tmp_path, table, config, stations
):
    write_store(tmp_path, table, config, stations)
    loaded, _ = read_feature_table(tmp_path, config, stations, until=config.split.test_end)
    assert loaded["t"].max() < config.split.test_end
    assert loaded["t"].max() >= config.split.test_end - pd.Timedelta(hours=1)
    assert (table["t"] >= config.split.test_end).any()  # the store has later rows
    assert len(loaded) == (table["t"] < config.split.test_end).sum()


def test_train_validation_and_test_rows_do_not_overlap(table, config, stations):
    datasets = build_datasets(table, config, stations, WEATHER)
    test = build_segment(table, config, stations, WEATHER, TEST)
    train_keys, val_keys, test_keys = keys(datasets.train), keys(datasets.val), keys(test)
    assert not train_keys & val_keys and not train_keys & test_keys and not val_keys & test_keys
    # Embargo: the target time of the last row of a segment is still inside the segment.
    embargo = config.split.embargo
    assert datasets.train.t.max() + embargo < config.split.train_end
    assert datasets.val.t.max() + embargo < config.split.val_end
    assert test.t.max() + embargo < config.split.test_end
    assert test.t.min() >= config.split.test_start
    # Same columns, order and categories as training.
    assert list(test.X.columns) == list(datasets.val.X.columns)
    assert list(test.X["station_id"].cat.categories) == list(
        datasets.val.X["station_id"].cat.categories
    )
    # Every test row has a target and lies in the test segment according to assign_segments.
    labels = assign_segments(pd.DatetimeIndex(test.t.unique()), config.split)
    assert set(labels) == {TEST} and test.y.notna().all()


def test_second_run_is_refused_when_the_result_file_exists(env, monkeypatch, capsys):
    env.result.write_text("old result", encoding="utf-8")

    def must_not_run(*args, **kwargs):
        raise AssertionError("nothing may be read or loaded")

    monkeypatch.setattr(score_test, "read_feature_table", must_not_run)
    monkeypatch.setattr(score_test, "load_champion", must_not_run)
    assert score_test.main(env.args) == 1
    assert "already scored" in capsys.readouterr().out
    assert env.result.read_text(encoding="utf-8") == "old result"


def test_check_prints_no_score_and_writes_nothing(env, monkeypatch, capsys):
    def no_predict(*args, **kwargs):
        raise AssertionError("--check must not predict")

    monkeypatch.setattr(lgb.LGBMRegressor, "predict", no_predict)
    assert score_test.main([*env.args, "--check"]) == 0
    out = capsys.readouterr().out
    assert not re.search(r"\b(mae|ratio|prediction)", out, re.IGNORECASE)
    assert "Champion: flowguard-water-level version 1" in out
    assert env.run_id in out
    assert "  2087: " in out
    assert "'built_at': '2026-07-02T00:00:00Z'" in out
    assert not env.result.exists()
    experiment = MlflowClient().get_experiment_by_name(score_test.EXPERIMENT)
    assert MlflowClient().search_runs([experiment.experiment_id]) == []


def test_check_fails_when_the_station_list_differs(env, monkeypatch, capsys):
    monkeypatch.setattr(
        lgb.LGBMRegressor, "booster_", SimpleNamespace(pandas_categorical=[["1", "2", "3"]])
    )
    assert score_test.main([*env.args, "--check"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "Station list" in captured.err


def test_scoring_prints_nothing_before_the_file_exists_and_logs_before_printing(
    env, monkeypatch, capsys
):
    seen = {}
    original = score_test.log_to_mlflow

    def spy(*args, **kwargs):
        seen["file_exists"] = env.result.exists()
        seen["printed"] = capsys.readouterr().out
        return original(*args, **kwargs)

    monkeypatch.setattr(score_test, "log_to_mlflow", spy)
    assert score_test.main(env.args, today="2026-12-01") == 0
    assert seen == {"file_exists": True, "printed": ""}
    out = capsys.readouterr().out
    assert "# MS3 test result" in out and "## Result: " in out
    text = env.result.read_text(encoding="utf-8")
    assert "Date (UTC): 2026-12-01" in text
    assert "version 1" in text and env.run_id in text and "git commit abc123" in text
    assert "Code: git commit deadbeef" in text

    experiment = MlflowClient().get_experiment_by_name(score_test.EXPERIMENT)
    runs = MlflowClient().search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.tags["champion_version"] == "1"
    assert "ratio_2087" in runs[0].data.metrics and "ratio_2087_normal" in runs[0].data.metrics
    names = {a.path for a in MlflowClient().list_artifacts(runs[0].info.run_id)}
    assert names == {"ms3_test_result.md"}  # the result file, no model

    # A second run is refused.
    assert score_test.main(env.args) == 1


def test_failure_before_the_write_prints_only_the_error(env, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise ValueError("injected failure")

    monkeypatch.setattr(score_test, "score_champion", boom)
    assert score_test.main(env.args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""  # nothing from the test segment
    assert "injected failure" in captured.err
    assert not env.result.exists()


def test_failure_after_the_write_keeps_the_file_and_still_prints(env, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError("logging failed")

    monkeypatch.setattr(score_test, "log_to_mlflow", boom)
    assert score_test.main(env.args) == 1
    out = capsys.readouterr().out
    assert env.result.exists() and "# MS3 test result" in out
    assert "logging to MLflow failed" in out and "logging failed" in out


def test_error_text_hides_the_tracking_address(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://secret.example.invalid/repo.mlflow")
    error = ConnectionError("cannot reach https://secret.example.invalid/repo.mlflow now")
    text = score_test.safe_message(error)
    assert "secret.example.invalid" not in text and "<hidden>" in text


@dataclass
class StubModel:
    """Predicts the target minus 0.5 cm for every row, so every MAE is 0.5."""

    y: np.ndarray
    feature_name_: list

    def predict(self, X):
        assert len(X) == len(self.y)
        return self.y - 0.5


def test_scoring_matches_a_hand_computation(table, config, stations):
    test = build_segment(table, config, stations, WEATHER, TEST)
    stub = StubModel(test.y.to_numpy(), list(test.X.columns))
    champion = score_test.Champion(stub, "1", "run", {}, MANIFEST)
    text, metrics = score_test.score_champion(
        table, test, champion, MANIFEST, config, ("abc", False), "store", "2026-12-01"
    )
    for station in ("2087", "2491", "2056"):
        y = test.y[test.station_id == station].to_numpy()
        persistence = np.abs(y).mean()
        assert metrics[f"mae_cm_{station}"] == pytest.approx(0.5)
        assert metrics[f"persistence_mae_cm_{station}"] == pytest.approx(persistence)
        assert metrics[f"ratio_{station}"] == pytest.approx(0.5 / persistence)

    # Normal band of one station by hand: W at t between the train 10th and 90th percentile.
    frame = table[table["station_id"] == "2087"].set_index("t")
    segments = assign_segments(pd.DatetimeIndex(frame.index), config.split)
    train_w = frame.loc[segments == TRAIN, "w_now"]
    low, high = train_w.quantile(0.10), train_w.quantile(0.90)
    in_test = test.station_id == "2087"
    w_test = frame.loc[pd.DatetimeIndex(test.t[in_test]), "w_now"].to_numpy()
    normal = (w_test > low) & (w_test < high)
    y_normal = test.y[in_test].to_numpy()[normal]
    assert metrics["ratio_2087_normal"] == pytest.approx(0.5 / np.abs(y_normal).mean())
    assert "test segment" in text and "Unvalidated test labels per station" in text


@pytest.mark.parametrize(
    "ratios, mae_andermatt, passed",
    [
        pytest.param({"2087": 0.8, "2491": 0.9, "2056": 0.7}, 2.5, True, id="all pass"),
        pytest.param(
            {"2087": 0.8, "2491": 1.0, "2056": 0.7}, 2.5, False, id="ratio 1 does not beat"
        ),
        pytest.param({"2087": 0.8, "2491": 0.9, "2056": 0.7}, 3.01, False, id="Andermatt 3.01 cm"),
        pytest.param(
            {"2087": 0.8, "2491": 0.9, "2056": 0.7}, 3.0, True, id="Andermatt exactly 3 cm"
        ),
        pytest.param({"2087": 0.8, "2491": 0.9, "2056": 0.81}, 2.5, False, id="Seedorf 0.81"),
        pytest.param({"2087": 0.8, "2491": 0.9, "2056": 0.8}, 2.5, True, id="Seedorf exactly 0.8"),
    ],
)
def test_judge_applies_the_criterion(ratios, mae_andermatt, passed):
    rows = [
        {"variant": score_test.CHAMPION, "station": s, "ratio": r, "mae_cm": 1.0}
        for s, r in ratios.items()
    ]
    scores = pd.DataFrame(rows)
    scores.loc[scores["station"] == "2087", "mae_cm"] = mae_andermatt
    checks, overall = score_test.judge(scores)
    assert overall is passed
    assert len(checks) == 5  # three stations, Andermatt limit, Seedorf limit


def test_the_criterion_is_quoted_from_the_doc():
    quote = " ".join(score_test.criterion_quote())
    assert "3 cm" in quote and "0.8" in quote and "persistence" in quote
    assert score_test.MAX_ANDERMATT_MAE_CM == 3.0 and score_test.MAX_SEEDORF_RATIO == 0.8
    assert all(line.startswith("- ") for line in score_test.criterion_quote())


def test_check_model_rejects_other_columns(table, config, stations):
    test = build_segment(table, config, stations, WEATHER, TEST)
    booster = SimpleNamespace(pandas_categorical=[list(test.X["station_id"].cat.categories)])
    good = SimpleNamespace(feature_name_=list(test.X.columns), booster_=booster)
    score_test.check_model(good, test, table)
    reordered = SimpleNamespace(feature_name_=list(test.X.columns)[::-1], booster_=booster)
    with pytest.raises(ValueError, match="differ"):
        score_test.check_model(reordered, test, table)
    unknown = SimpleNamespace(feature_name_=[*test.X.columns, "not_a_column"], booster_=booster)
    with pytest.raises(ValueError, match="not in the table"):
        score_test.check_model(unknown, test, table)
