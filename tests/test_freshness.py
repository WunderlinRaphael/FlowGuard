"""Tests for the freshness check (fixed clock, fake manifests, no network)."""

from datetime import UTC, datetime, timedelta

import pytest

from flowguard.common.raw_store import RawStore
from flowguard.features import freshness
from flowguard.features.feature_store import FeatureStore

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
LIMIT = timedelta(hours=24)


def manifest(bafu, weather):
    return {"newest_fetched_at": {"bafu": bafu, "weather": weather}}


@pytest.mark.parametrize(
    "fetched, ok, expected",
    [
        pytest.param(
            manifest("2026-11-30T09:00:00Z", "2026-11-30T09:00:00Z"),
            True,
            ["bafu: 3.0 h old, limit 24 h, ok", "weather: 3.0 h old, limit 24 h, ok"],
            id="both fresh",
        ),
        pytest.param(
            manifest("2026-11-30T09:00:00Z", "2026-11-28T09:00:00Z"),
            False,
            ["bafu: 3.0 h old, limit 24 h, ok", "weather: 51.0 h old, limit 24 h, stale"],
            id="one source stale",
        ),
        pytest.param(
            manifest("2026-11-29T12:00:00Z", "2026-11-30T11:00:00Z"),
            True,
            ["bafu: 24.0 h old, limit 24 h, ok", "weather: 1.0 h old, limit 24 h, ok"],
            id="exactly at the limit is fresh",
        ),
        pytest.param(
            {"newest_fetched_at": {"bafu": "2026-11-30T09:00:00Z"}},
            False,
            ["bafu: 3.0 h old, limit 24 h, ok", "weather: limit 24 h, missing"],
            id="source missing",
        ),
        pytest.param(
            manifest("2026-11-30T09:00:00Z", None),
            False,
            ["bafu: 3.0 h old, limit 24 h, ok", "weather: limit 24 h, missing"],
            id="source null",
        ),
        pytest.param(
            {},
            False,
            ["bafu: limit 24 h, missing", "weather: limit 24 h, missing"],
            id="no timestamps at all",
        ),
        pytest.param(
            manifest("yesterday", "2026-11-30T09:00:00Z"),
            False,
            ["bafu: limit 24 h, malformed", "weather: 3.0 h old, limit 24 h, ok"],
            id="malformed text",
        ),
        pytest.param(
            manifest("2026-11-30T09:00:00", "2026-11-30T09:00:00Z"),
            False,
            ["bafu: limit 24 h, malformed", "weather: 3.0 h old, limit 24 h, ok"],
            id="no time zone",
        ),
    ],
)
def test_check_manifest(fetched, ok, expected):
    lines, result = freshness.check_manifest(fetched, NOW, LIMIT)
    assert lines == expected
    assert result is ok


def write_manifest(store, fetched):
    raw = RawStore(store)
    FeatureStore(raw.fs, raw.root, "v1").write_manifest(fetched)


def test_exit_code_is_zero_when_fresh(tmp_path, capsys):
    write_manifest(tmp_path, manifest("2026-11-30T09:00:00Z", "2026-11-30T09:00:00Z"))
    assert freshness.main(["--store", str(tmp_path)], now=NOW) == 0
    assert capsys.readouterr().out.splitlines()[0] == "bafu: 3.0 h old, limit 24 h, ok"


def test_exit_code_is_one_when_stale_and_the_limit_is_an_argument(tmp_path, capsys):
    write_manifest(tmp_path, manifest("2026-11-30T09:00:00Z", "2026-11-30T09:00:00Z"))
    assert freshness.main(["--store", str(tmp_path), "--limit-hours", "1"], now=NOW) == 1
    assert "bafu: 3.0 h old, limit 1 h, stale" in capsys.readouterr().out


def test_the_default_limit_comes_from_the_config(tmp_path, capsys):
    write_manifest(tmp_path, manifest("2026-11-30T09:00:00Z", "2026-11-30T09:00:00Z"))
    freshness.main(["--store", str(tmp_path)], now=NOW)
    assert "limit 24 h" in capsys.readouterr().out


def test_exit_code_is_one_without_a_manifest(tmp_path, capsys):
    assert freshness.main(["--store", str(tmp_path)], now=NOW) == 1
    assert "no feature manifest" in capsys.readouterr().out
