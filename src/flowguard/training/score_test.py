"""One-off scoring of the champion on the test segment.

    uv run --group train python -m flowguard.training.score_test --check
    uv run --group train python -m flowguard.training.score_test

The test segment is scored once. The result is written to docs/ms3_test_result.md; while that
file exists the command refuses to score again. --check loads everything and verifies that the
model fits the table, but computes and prints no score. Only the champion and persistence are
scored. Nothing from the test segment is printed before the result file exists.
"""

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime

import mlflow
import numpy as np
from mlflow import MlflowClient

from flowguard.common.pipeline_config import load_pipeline_config
from flowguard.common.raw_store import default_store_path
from flowguard.common.split import TEST
from flowguard.common.stations import load_stations
from flowguard.training import bands, ladder, report
from flowguard.training.data import WEATHER, build_segment, read_feature_table
from flowguard.training.registry import ALIAS, REGISTERED_MODEL
from flowguard.training.train import REPO_ROOT, git_info, is_file_store, resolve_tracking_uri

RESULT_PATH = REPO_ROOT / "docs" / "ms3_test_result.md"
EVALUATION_DOC = REPO_ROOT / "docs" / "evaluation.md"
EXPERIMENT = "flowguard-test"
# The champion is a lightgbm_weather model; the name keeps the report tables unchanged.
CHAMPION = "lightgbm_weather"
# The two station limits of the success criterion (docs/evaluation.md, section "Success criterion").
ANDERMATT, SEEDORF = "2087", "2056"
MAX_ANDERMATT_MAE_CM = 3.0
MAX_SEEDORF_RATIO = 0.8


@dataclass(frozen=True)
class Champion:
    model: object
    version: str
    run_id: str
    tags: dict  # tags of the training run
    manifest: dict  # feature manifest of the training run


def safe_message(error):
    """The error text without the tracking address and login, which can appear in connection errors."""
    text = f"{type(error).__name__}: {error}"
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        secret = os.environ.get(name)
        if secret:
            text = text.replace(secret, "<hidden>")
    return text


def load_champion():
    """The model that holds the alias, with the tags and the feature manifest of its training run."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    run = client.get_run(version.run_id)
    manifest = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/_manifest.json")
    model = mlflow.lightgbm.load_model(f"models:/{REGISTERED_MODEL}@{ALIAS}")
    return Champion(model, str(version.version), version.run_id, dict(run.data.tags), manifest)


def check_model(model, test, table):
    """Raise ValueError if the model does not fit the test set: columns, order or station list."""
    names = list(model.feature_name_)
    missing = [n for n in names if n not in table.columns]
    if missing:
        raise ValueError(f"Model features that are not in the table: {missing}")
    if names != list(test.X.columns):
        raise ValueError("The model's feature names differ from the columns of the test set")
    stored = model.booster_.pandas_categorical
    expected = [list(test.X["station_id"].cat.categories)]
    if stored is None or [list(c) for c in stored] != expected:
        raise ValueError(f"Station list of the model {stored} differs from {expected}")


def criterion_quote(path=None):
    """The bullets of the "Success criterion" section of docs/evaluation.md, as written there."""
    lines = (path or EVALUATION_DOC).read_text(encoding="utf-8").splitlines()
    start = lines.index("## Success criterion") + 1
    quote = []
    for line in lines[start:]:
        if line.startswith("## "):
            break
        if line.strip():
            quote.append(line)
    return quote


def judge(scores):
    """The overall success criterion. Returns (list of (text, passed), overall passed).

    scores: ladder.score_variants result with the champion and persistence. "Beat persistence"
    is a ratio strictly below 1; the two limits are compared unrounded with <=.
    """
    mine = scores[scores["variant"] == CHAMPION].set_index("station")
    checks = []
    for station in sorted(mine.index):
        ratio = mine.loc[station, "ratio"]
        checks.append((f"{station} beats persistence: ratio {ratio:.3f} < 1", bool(ratio < 1)))
    mae = mine.loc[ANDERMATT, "mae_cm"]
    checks.append(
        (f"Andermatt {ANDERMATT}: overall MAE {mae:.3f} cm <= {MAX_ANDERMATT_MAE_CM:g} cm",
         bool(mae <= MAX_ANDERMATT_MAE_CM))
    )  # fmt: skip
    ratio = mine.loc[SEEDORF, "ratio"]
    checks.append(
        (f"Seedorf {SEEDORF}: ratio {ratio:.3f} <= {MAX_SEEDORF_RATIO:g} of persistence",
         bool(ratio <= MAX_SEEDORF_RATIO))
    )  # fmt: skip
    return checks, all(passed for _, passed in checks)


def short(manifest):
    """The parts of a feature manifest that identify the data (the full file is long)."""
    keys = ("feature_version", "built_at", "code_version", "newest_fetched_at")
    return {key: manifest.get(key) for key in keys}


def provenance(champion, current_manifest, git, store, today):
    commit, dirty = git
    tags = champion.tags
    return [
        "## Provenance",
        "",
        f"- Date (UTC): {today}",
        f"- Champion: {REGISTERED_MODEL} version {champion.version} (alias {ALIAS}), run {champion.run_id}",
        (
            f"- Training run: git commit {tags.get('git_commit')}, feature version "
            f"{tags.get('feature_version')}, feature table built {tags.get('feature_built_at')}"
        ),
        f"- Training run, newest fetched data: {tags.get('feature_newest_fetched_at')}",
        f"- Manifest of the training run (_manifest.json): {short(champion.manifest)}",
        f"- Manifest at scoring time: {short(current_manifest)}",
        f"- Code: git commit {commit}, tree dirty: {dirty}",
        f"- Store: {store}",
    ]


def score_champion(table, test, champion, manifest, config, git, store, today):
    """Compute everything. Returns (markdown text, metrics for MLflow). Prints nothing."""
    names = list(champion.model.feature_name_)
    prediction = champion.model.predict(test.X[names])
    predictions = {"persistence": np.zeros(len(test.y)), CHAMPION: prediction}
    variants = list(predictions)

    fits = {name: ladder.Fit(prediction=p, seconds=0.0) for name, p in predictions.items()}
    scores = ladder.score_variants(fits, test)

    frames = report.band_frames(table, config)
    band_table = bands.band_report(frames, config.evaluation)
    rows = report.validation_rows(test, predictions, report.row_bands(frames))
    band_scores = report.score_by_band(rows, variants, band_table, config.evaluation, TEST)
    shares = report.label_shares(rows)
    state_scores = report.score_by_state(rows, variants, config.evaluation)

    checks, passed = judge(scores)
    start, end = config.split.test_start.date(), config.split.test_end.date()
    lines = ["# MS3 test result", "", f"Test segment {start} to {end}, scored once.", ""]
    lines += provenance(champion, manifest, git, store, today)
    lines += ["", "## Success criterion (docs/evaluation.md)", ""]
    lines += criterion_quote()
    lines += ["", f"## Result: {'PASS' if passed else 'FAIL'}", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'}: {text}" for text, ok in checks]
    lines += [
        "",
        "Only the overall criterion has a pass or fail. Bands and label groups are reported below.",
        "",
        "## Overall per station",
        "",
        "```",
        report.format_table(
            scores[["variant", "station", "val_rows", "mae_cm", "ratio"]].rename(
                columns={"val_rows": "test_rows"}
            ),
            mae_cm="{:.2f}",
            ratio="{:.2f}",
        ),
        "```",
        "",
    ]
    text = (
        "\n".join(lines)
        + "\n"
        + report.format_report(
            manifest,
            shares,
            band_scores,
            state_scores,
            None,
            config.evaluation,
            no_band=rows["band"].isna().sum(),
            segment="test",
        )
    )

    mine = scores.set_index(["variant", "station"])
    metrics = report.band_metrics(band_scores, CHAMPION)
    for station in sorted(scores["station"].unique()):
        metrics[f"mae_cm_{station}"] = mine.loc[(CHAMPION, station), "mae_cm"]
        metrics[f"ratio_{station}"] = mine.loc[(CHAMPION, station), "ratio"]
        metrics[f"persistence_mae_cm_{station}"] = mine.loc[("persistence", station), "mae_cm"]
    return text, {name: float(value) for name, value in metrics.items()}


def write_once(path, text):
    """Write the result file. Mode "x" fails if the file exists, so a second scoring cannot overwrite it."""
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def log_to_mlflow(champion, metrics, git, path):
    """One run in the experiment flowguard-test: metrics, tags and the result file. No model."""
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="test-scoring"):
        mlflow.set_tags(
            {
                "champion_version": champion.version,
                "champion_run_id": champion.run_id,
                "training_git_commit": champion.tags.get("git_commit", ""),
                "feature_version": champion.tags.get("feature_version", ""),
                "git_commit": git[0],
                "git_dirty": str(git[1]),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(path))


def describe(champion, test, manifest, git):
    """The --check output: counts and provenance, no scores."""
    counts = test.station_id.value_counts().sort_index()
    lines = ["Test rows with a target per station (no scores are computed):"]
    lines += [f"  {station}: {count}" for station, count in counts.items()]
    lines += [
        f"Champion: {REGISTERED_MODEL} version {champion.version}, run {champion.run_id}",
        (
            f"Training run tags: git commit {champion.tags.get('git_commit')}, "
            f"feature version {champion.tags.get('feature_version')}"
        ),
        f"Manifest of the training run: {short(champion.manifest)}",
        f"Manifest now: {short(manifest)}",
        f"Code: git commit {git[0]}, tree dirty: {git[1]}",
        "Model features, order and station list match the table.",
    ]
    return "\n".join(lines)


def main(argv=None, today=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", default=None, help="local folder or gs:// path")
    parser.add_argument(
        "--check", action="store_true", help="verify the model and the table, score nothing"
    )
    args = parser.parse_args(argv)
    store = args.store or default_store_path()

    if not args.check and RESULT_PATH.exists():
        print(f"The test segment was already scored ({RESULT_PATH.name} exists). It runs once.")
        return 1

    # Everything up to the write is silent about the test data: only an error may be printed.
    # Any error is caught on purpose, so that nothing but its (cleaned) text reaches the output.
    try:
        tracking_uri = resolve_tracking_uri()
        if is_file_store(tracking_uri):
            raise ValueError("The champion is in the model registry: set MLFLOW_TRACKING_URI")
        mlflow.set_tracking_uri(tracking_uri)

        config, stations = load_pipeline_config(), load_stations()
        table, manifest = read_feature_table(store, config, stations, until=config.split.test_end)
        champion = load_champion()
        test = build_segment(table, config, stations, WEATHER, TEST)
        if len(test.y) == 0:
            raise ValueError("No test rows with a target in the table")
        check_model(champion.model, test, table)
        git = git_info()
        if args.check:
            print(describe(champion, test, manifest, git))
            return 0

        today = today or datetime.now(UTC).date().isoformat()
        text, metrics = score_champion(table, test, champion, manifest, config, git, store, today)
        write_once(RESULT_PATH, text)
    except Exception as error:  # noqa: BLE001
        print(safe_message(error), file=sys.stderr)
        return 1

    # The file exists now. Log first, then print the scores.
    try:
        log_to_mlflow(champion, metrics, git, RESULT_PATH)
        failed = None
    except Exception as error:  # noqa: BLE001
        failed = error
    print(text)
    if failed:
        print(f"The result file was written, but logging to MLflow failed: {safe_message(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
