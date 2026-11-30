"""Tests for the evaluation report on synthetic predictions (no network, no MLflow server)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from training_helpers import make_config, make_table

from flowguard.common.evaluation import EvaluationConfig
from flowguard.common.stations import load_stations
from flowguard.training import bands, ladder, report, train
from flowguard.training.data import Dataset

RULES = EvaluationConfig(min_episodes_per_band=5, episode_gap_hours=24, pool_thin_bands=True)
NO_POOL = replace(RULES, pool_thin_bands=False)
START = pd.Timestamp("2026-01-01", tz="UTC")
TRAIN_HOURS, VAL_HOURS = 1000, 600
STATIONS = ("A", "B", "C")
# A flood block is 3 hours of high water; blocks are 48 h apart, so each one is an episode.
BLOCK, SPACING = 3, 48


def make_frames(floods):
    """floods: {station: first block numbers} inside the validation segment. y_delta is 1 cm."""
    index = pd.date_range(START, periods=TRAIN_HOURS + VAL_HOURS, freq="h")
    frames = {}
    for station in STATIONS:
        w = np.full(len(index), 3.0)
        w[:TRAIN_HOURS] = np.random.default_rng(0).uniform(2, 4, TRAIN_HOURS)
        for k in floods.get(station, ()):
            start = TRAIN_HOURS + k * SPACING
            w[start : start + BLOCK] = 10.0
        segment = ["train"] * TRAIN_HOURS + ["val"] * VAL_HOURS
        frames[station] = pd.DataFrame({"w": w, "y_delta_cm": 1.0, "segment": segment}, index=index)
    return frames


def make_val(frames, states=None, order=None):
    """Validation Dataset of all val rows. states: {station: function(t position) -> state}."""
    parts = []
    for station, frame in frames.items():
        val = frame[frame["segment"] == "val"]
        state = [(states or {}).get(station, lambda i: "2")(i) for i in range(len(val))]
        parts.append(
            pd.DataFrame({"station_id": station, "t": val.index, "y": 1.0, "state": state})
        )
    rows = pd.concat(parts, ignore_index=True)
    if order is not None:
        rows = rows.iloc[order].reset_index(drop=True)
    return Dataset(
        X=pd.DataFrame(index=rows.index),
        y=rows["y"],
        station_id=rows["station_id"],
        t=rows["t"],
        y_state=rows["state"],
    )


def predict(val, error_by_band, bands_of_row):
    """Prediction = target - error, where the error depends on the band of the row."""
    keys = pd.MultiIndex.from_arrays([val.station_id, val.t])
    band = bands_of_row.reindex(keys).to_numpy()
    return val.y.to_numpy() - np.array([error_by_band[b] for b in band])


def scored(floods, evaluation=RULES, states=None, errors=None):
    frames = make_frames(floods)
    val = make_val(frames, states)
    bands_of_row = report.row_bands(frames)
    errors = errors or {"low": 0.5, "normal": 0.5, "flood": 0.2}
    rows = report.validation_rows(
        val,
        {"persistence": np.zeros(len(val.y)), "model": predict(val, errors, bands_of_row)},
        bands_of_row,
    )
    band_table = bands.band_report(frames, evaluation)
    return rows, report.score_by_band(rows, ["persistence", "model"], band_table, evaluation)


def pick(frame, station, band, variant="model"):
    found = frame[
        (frame["station"] == station) & (frame["band"] == band) & (frame["variant"] == variant)
    ]
    assert len(found) == 1
    return found.iloc[0]


def test_normal_band_is_scored_and_persistence_ratio_is_one():
    _, result = scored({})
    normal = pick(result, "A", "normal")
    assert normal["evaluable"] and not normal["pooled"]
    assert normal["mae_cm"] == pytest.approx(0.5)
    assert normal["ratio"] == pytest.approx(0.5)
    assert pick(result, "A", "normal", "persistence")["ratio"] == pytest.approx(1.0)


def test_band_with_too_few_episodes_is_not_evaluable():
    # Station A has 2 flood episodes, pooling is off: reported with rows and reason, no MAE.
    _, result = scored({"A": (0, 1)}, evaluation=NO_POOL)
    flood = pick(result, "A", "flood")
    assert not flood["evaluable"] and not flood["pooled"]
    assert flood["rows"] == 2 * BLOCK and flood["episodes"] == 2
    assert "2 episodes" in flood["reason"]
    assert np.isnan(flood["mae_cm"]) and np.isnan(flood["ratio"])


def test_band_without_rows_is_not_evaluable():
    _, result = scored({"A": (0,)}, evaluation=NO_POOL)
    low = pick(result, "A", "low")
    assert low["rows"] == 0 and not low["evaluable"] and low["reason"] == "no rows"


def test_thin_band_is_pooled_over_the_rows_of_all_stations():
    # Two episodes per station at different times: 6 pooled episodes, enough to pool.
    floods = {"A": (0, 3), "B": (1, 4), "C": (2, 5)}
    frames = make_frames(floods)
    val = make_val(frames)
    bands_of_row = report.row_bands(frames)
    # Different error per station inside the flood band, so the pooled MAE is a real mean.
    prediction = val.y.to_numpy() - np.where(
        bands_of_row.reindex(pd.MultiIndex.from_arrays([val.station_id, val.t])).to_numpy()
        == "flood",
        val.station_id.map({"A": 0.2, "B": 0.4, "C": 0.6}).to_numpy(),
        0.5,
    )
    rows = report.validation_rows(val, {"model": prediction}, bands_of_row)
    band_table = bands.band_report(frames, RULES)
    result = report.score_by_band(rows, ["model"], band_table, RULES)
    for station in STATIONS:
        flood = pick(result, station, "flood")
        assert flood["pooled"] and flood["evaluable"]
        assert flood["mae_cm"] == pytest.approx(0.4)  # (0.2 + 0.4 + 0.6) / 3, equal row counts
        assert flood["rows"] == 2 * BLOCK  # the station's own rows stay visible
    # In MLflow a pooled band is logged once, not per station.
    metrics = report.band_metrics(result, "model")
    assert metrics["mae_cm_pooled_flood"] == pytest.approx(0.4)
    assert not any(k.startswith("mae_cm_A_flood") for k in metrics)
    assert "mae_cm_A_normal" in metrics


def test_station_without_rows_in_a_pooled_band_shows_no_score():
    # C has no flood rows of its own; A and B together have 6 episodes, so the band is pooled.
    _, result = scored({"A": (0, 1, 2), "B": (3, 4, 5)})
    none = pick(result, "C", "flood")
    assert none["pooled"] and none["evaluable"] and none["rows"] == 0
    assert np.isnan(none["mae_cm"]) and np.isnan(none["ratio"])
    assert none["reason"] == "no rows"
    # The pooled score itself is unchanged: all flood rows have error 0.2, persistence 1.
    assert none["pooled_mae_cm"] == pytest.approx(0.2)
    assert pick(result, "A", "flood")["mae_cm"] == pytest.approx(0.2)
    assert pick(result, "A", "flood")["reason"] == ""
    # Still logged once, with the pooled values and not with the empty station's NaN.
    metrics = report.band_metrics(result, "model")
    assert metrics["mae_cm_pooled_flood"] == pytest.approx(0.2)
    assert metrics["ratio_pooled_flood"] == pytest.approx(0.2)
    assert not any(k.startswith(("mae_cm_C_flood", "ratio_C_flood")) for k in metrics)
    assert all(np.isfinite(v) for v in metrics.values())


def test_weather_comparison_shows_the_pooled_flag_and_no_score_without_rows():
    variants = ["persistence", "ridge_level", "ridge_weather"]
    frames = make_frames({"A": (0, 1, 2), "B": (3, 4, 5)})
    val = make_val(frames)
    bands_of_row = report.row_bands(frames)
    rows = report.validation_rows(
        val,
        {v: np.full(len(val.y), 0.0 if v == "persistence" else 0.5) for v in variants},
        bands_of_row,
    )
    result = report.score_by_band(rows, variants, bands.band_report(frames, RULES), RULES)
    comparison = report.weather_comparison(
        result, make_scores(variants, dict.fromkeys(variants, 1.0))
    )
    assert "pooled" in comparison.columns
    flood_c = comparison[(comparison["station"] == "C") & (comparison["band"] == "flood")].iloc[0]
    assert (
        flood_c["pooled"] and np.isnan(flood_c["ratio_with"]) and np.isnan(flood_c["ratio_change"])
    )
    flood_a = comparison[(comparison["station"] == "A") & (comparison["band"] == "flood")].iloc[0]
    assert flood_a["pooled"] and not np.isnan(flood_a["ratio_with"])
    normal_a = comparison[(comparison["station"] == "A") & (comparison["band"] == "normal")].iloc[0]
    assert not normal_a["pooled"]


def test_pooled_set_that_is_still_too_thin_is_not_evaluable():
    _, result = scored({"A": (0,), "B": (1,)})
    flood = pick(result, "A", "flood")
    assert not flood["evaluable"] and "pooled set 2" in flood["reason"]


def test_band_is_matched_by_station_and_time_not_by_position():
    frames = make_frames({"A": (0, 1, 2, 3, 4)})
    bands_of_row = report.row_bands(frames)
    ordered = make_val(frames)
    order = np.random.default_rng(1).permutation(len(ordered.y))
    shuffled = make_val(frames, order=order)
    a = report.validation_rows(ordered, {"m": np.arange(len(ordered.y), dtype=float)}, bands_of_row)
    # Same prediction value for the same (station, t), but the rows arrive in another order.
    b = report.validation_rows(
        shuffled, {"m": np.arange(len(ordered.y), dtype=float)[order]}, bands_of_row
    )
    a, b = (x.set_index(["station", "t"]).sort_index() for x in (a, b))
    pd.testing.assert_frame_equal(a, b)
    assert (b["band"] == "flood").sum() == 5 * BLOCK


def test_validation_rows_checks_lengths_and_keys():
    frames = make_frames({})
    val = make_val(frames)
    bands_of_row = report.row_bands(frames)
    with pytest.raises(ValueError, match="predictions"):
        report.validation_rows(val, {"m": np.zeros(len(val.y) - 1)}, bands_of_row)
    with pytest.raises(ValueError, match="not in the feature table"):
        report.validation_rows(val, {"m": np.zeros(len(val.y))}, bands_of_row.iloc[:-5])
    # The same (station, t) twice.
    t = val.t.copy()
    t.iloc[1] = t.iloc[0]
    doubled = Dataset(
        X=val.X,
        y=val.y,
        station_id=val.station_id.where(val.t.index != 1, val.station_id.iloc[0]),
        t=t,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        report.validation_rows(doubled, {"m": np.zeros(len(val.y))}, bands_of_row)


def test_row_without_w_at_t_is_in_no_band():
    frames = make_frames({})
    frames["A"].loc[frames["A"]["segment"] == "val", "w"] = np.nan
    val = make_val(frames)
    rows = report.validation_rows(val, {"m": np.zeros(len(val.y))}, report.row_bands(frames))
    assert rows[rows["station"] == "A"]["band"].isna().all()
    assert rows[rows["station"] == "B"]["band"].notna().all()


def test_label_shares_and_groups_follow_the_release_state():
    # A: validated first 300 hours (state 2), then empty. B: state 1 only. C: all empty.
    states = {
        "A": lambda i: "2" if i < 300 else None,
        "B": lambda i: "1",
        "C": lambda i: None,
    }
    # Five flood episodes at A, all in the unvalidated half (hours 300+: blocks 7..11).
    frames = make_frames({"A": (7, 8, 9, 10, 11)})
    val = make_val(frames, states)
    bands_of_row = report.row_bands(frames)
    rows = report.validation_rows(val, {"persistence": np.zeros(len(val.y))}, bands_of_row)

    shares = report.label_shares(rows).set_index("station")
    assert shares.loc["A", "unvalidated_share"] == pytest.approx(300 / VAL_HOURS)
    assert shares.loc["B", "unvalidated_share"] == 1.0  # state 1 is provisional
    assert shares.loc["C", "unvalidated_share"] == 1.0

    state = report.score_by_state(rows, ["persistence"], RULES)

    def group(station, name, band):
        found = state[
            (state["station"] == station) & (state["group"] == name) & (state["band"] == band)
        ]
        return found.iloc[0]

    assert group("A", "validated", "normal")["evaluable"]
    assert group("A", "unvalidated", "flood")["evaluable"]  # 5 episodes inside the group
    assert not group("A", "validated", "flood")["evaluable"]  # no flood rows there
    assert group("C", "validated", "normal")["rows"] == 0  # no validated group at all
    assert group("C", "validated", "normal")["reason"] == "no rows"


def make_scores(variants, ratio):
    return pd.DataFrame(
        [
            {"variant": v, "station": s, "val_rows": 10, "mae_cm": 2.0, "ratio": ratio[v],
             "fit_seconds": 0.0, "best_iteration": None}
            for v in variants
            for s in STATIONS
        ]
    )  # fmt: skip


def test_weather_comparison_pairs_and_difference():
    variants = ["persistence", "ridge_level", "ridge_weather", "lightgbm_level", "lightgbm_weather"]
    rows, result = None, None
    frames = make_frames({})
    val = make_val(frames)
    bands_of_row = report.row_bands(frames)
    n = len(val.y)
    rows = report.validation_rows(
        val, {v: np.full(n, 0.0 if v == "persistence" else 0.5) for v in variants}, bands_of_row
    )
    result = report.score_by_band(rows, variants, bands.band_report(frames, RULES), RULES)
    scores = make_scores(variants, {v: 1.0 for v in variants} | {"ridge_weather": 0.8})
    comparison = report.weather_comparison(result, scores)

    assert set(comparison["with"]) == {"ridge_weather", "lightgbm_weather"}  # no _era variant
    ridge = comparison[(comparison["with"] == "ridge_weather") & (comparison["band"] == "all")]
    assert len(ridge) == 3
    assert ridge["ratio_change"].iloc[0] == pytest.approx(-0.2)
    normal = comparison[(comparison["band"] == "normal") & (comparison["station"] == "A")]
    assert (normal["ratio_change"] == 0).all()


def test_weather_comparison_is_empty_without_a_pair():
    scores = make_scores(["persistence", "ridge_level"], {"persistence": 1.0, "ridge_level": 1.0})
    assert report.weather_comparison(pd.DataFrame(columns=report_columns()), scores).empty


def report_columns():
    return [
        "variant",
        "station",
        "band",
        "rows",
        "evaluable",
        "pooled",
        "reason",
        "mae_cm",
        "ratio",
    ]


@pytest.fixture(scope="module")
def synthetic_run():
    config, stations = make_config(), load_stations()
    table = make_table(config, stations)
    variants = [
        v for v in ladder.VARIANTS if v.name in ("persistence", "ridge_level", "ridge_weather")
    ]
    results = train.run_ladder(table, config, stations, variants, 7)
    fits = {name: fit for name, (_, _, fit) in results.items()}
    scores = ladder.score_variants(fits, next(iter(results.values()))[1].val)
    manifest = {
        "feature_version": "v1",
        "built_at": "2026-07-02T00:00:00Z",
        "newest_fetched_at": {"bafu": "2026-07-01T00:00:00Z", "weather": "2026-07-01T00:00:00Z"},
    }
    return config, table, results, scores, manifest


def test_evaluate_uses_only_validation_rows_and_prints_the_header(synthetic_run):
    config, table, results, scores, manifest = synthetic_run
    evaluation = report.evaluate(table, results, scores, manifest, config)
    per_station = evaluation.band_scores[evaluation.band_scores["variant"] == "persistence"]
    total = per_station.groupby("station")["rows"].sum()
    assert (
        total == scores[scores["variant"] == "persistence"].set_index("station")["val_rows"]
    ).all()
    assert "Feature version: v1" in evaluation.text
    assert "BAFU 2026-07-01T00:00:00Z" in evaluation.text
    assert "Unvalidated validation labels per station: " in evaluation.text
    assert "unvalidated" in evaluation.text and "not evaluable" in evaluation.text
    assert "own row count" in evaluation.text
    assert not evaluation.comparison.empty  # ridge_level and ridge_weather are both present


def test_evaluate_refuses_variants_scored_on_different_rows(synthetic_run):
    config, table, results, scores, manifest = synthetic_run
    variant, datasets, fit = results["ridge_level"]
    val = datasets.val
    cut = Dataset(
        X=val.X.head(10),
        y=val.y.head(10),
        station_id=val.station_id.head(10),
        t=val.t.head(10),
        y_state=val.y_state.head(10),
    )
    broken = dict(results)
    broken["ridge_level"] = (variant, replace(datasets, val=cut), fit)
    with pytest.raises(ValueError, match="different validation rows"):
        report.evaluate(table, broken, scores, manifest, config)
