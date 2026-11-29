"""Compare the model ladder on the validation segment and log every run to MLflow.

    uv run --group train python -m flowguard.training.train --store <path or gs://...> [--register]

The test segment is not read or scored here; it is scored once at the end of MS3.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import mlflow
import pandas as pd
from mlflow import MlflowClient

from flowguard.common.pipeline_config import load_pipeline_config
from flowguard.common.raw_store import default_store_path
from flowguard.common.stations import load_stations
from flowguard.training import ladder, registry, report
from flowguard.training.data import LEVEL, WEATHER, build_datasets, read_feature_table

log = logging.getLogger(__name__)

EXPERIMENT = "flowguard-ladder"
REGISTERED_VARIANT = "lightgbm_weather"  # the model that goes to the registry
REPO_ROOT = Path(__file__).resolve().parents[3]


def default_tracking_uri():
    # A local folder, git-ignored. Absolute, so the result does not depend on the working folder.
    return (REPO_ROOT / "mlruns").as_uri()


def resolve_tracking_uri(cli_value=None):
    """--tracking-uri wins, then the environment variable, then the local folder."""
    return cli_value or os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri()


def is_file_store(uri):
    return urlparse(uri).scheme in ("", "file")


def git_info(root=REPO_ROOT):
    """(commit, dirty). Commit from the environment (CI), else read from git, else "unknown".

    Only reads, never changes the repository.
    """
    commit = os.environ.get("GIT_COMMIT") or os.environ.get("GITHUB_SHA")
    dirty = None
    try:
        if commit is None:
            commit = _git(root, "rev-parse", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        pass
    return commit or "unknown", dirty


def _git(root, *args):
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30
    )
    return out.stdout.strip()


def select_variants(features):
    """Persistence is always in; level and weather select the others."""
    return [
        v
        for v in ladder.VARIANTS
        if v.feature_set is None or features == "all" or v.feature_set == features
    ]


def run_ladder(table, config, stations, variants, seed):
    """Fit every variant. Returns {variant name: (Variant, Datasets, Fit)}."""
    results = {}
    for variant in variants:
        # Persistence needs no inputs, only the validation rows (the same for every variant).
        feature_set = variant.feature_set or LEVEL
        start = time.perf_counter()
        datasets = build_datasets(
            table, config, stations, feature_set, weather_era_only=variant.weather_era_only
        )
        log.info("built datasets for %s in %.1fs", variant.name, time.perf_counter() - start)
        if len(datasets.val.y) == 0 or len(datasets.train.y) == 0:
            raise ValueError(f"No train or validation rows for {variant.name}")
        log.info("fitting %s", variant.name)
        results[variant.name] = (variant, datasets, ladder.run_variant(variant, datasets, seed))
    return results


def log_run(
    variant,
    datasets,
    fit,
    scores,
    manifest,
    config,
    seed,
    git,
    log_model=False,
    band_metrics=None,
    report_text=None,
):
    """One MLflow run per variant: params, metrics per station, tags for provenance.

    With log_model the fitted LightGBM model is logged too. band_metrics (a dict) is logged
    together with the overall metrics, report_text as a text artifact. Returns (run_id, model_uri); model_uri is
    None when no model is logged.
    """
    commit, dirty = git
    params = {"feature_set": variant.feature_set or "none", "seed": seed}
    params["weather_era_only"] = variant.weather_era_only
    params["train_rows"] = len(datasets.train.y)
    params["val_rows"] = len(datasets.val.y)
    for name, data in (("train", datasets.train), ("val", datasets.val)):
        params[f"{name}_first_t"] = data.t.min().isoformat()
        params[f"{name}_last_t"] = data.t.max().isoformat()
    if variant.model == "ridge":
        params.update({f"ridge_{k}": v for k, v in ladder.RIDGE_PARAMS.items()})
    if variant.model == "lightgbm":
        params.update({f"lgbm_{k}": v for k, v in ladder.LIGHTGBM_PARAMS.items()})
        params["lgbm_early_stopping_rounds"] = ladder.EARLY_STOPPING_ROUNDS

    model_uri = None
    with mlflow.start_run(run_name=variant.name) as active:
        mlflow.log_params(params)
        mlflow.set_tags(
            {
                "model": variant.model,
                "git_commit": commit,
                "git_dirty": str(dirty),
                "feature_version": manifest["feature_version"],
                "feature_built_at": manifest["built_at"],
                "feature_code_version": manifest["code_version"],
                "feature_newest_fetched_at": json.dumps(manifest["newest_fetched_at"]),
            }
        )
        # The split dates and the model parameters, as one file next to the run.
        mlflow.log_dict(
            {
                "split": {k: str(v) for k, v in asdict(config.split).items()},
                "first_weather_origin": config.first_weather_origin.isoformat(),
                "ridge": ladder.RIDGE_PARAMS,
                "lightgbm": ladder.LIGHTGBM_PARAMS,
            },
            "config.json",
        )
        # The feature table this run was trained on, as the feature pipeline wrote it.
        mlflow.log_dict(manifest, "_manifest.json")
        # One request for all metrics: every call to the hosted server takes time.
        metrics = {"fit_seconds": fit.seconds}
        for _, row in scores.iterrows():
            metrics[f"mae_cm_{row['station']}"] = row["mae_cm"]
            metrics[f"ratio_{row['station']}"] = row["ratio"]
        if fit.best_iteration is not None:
            metrics["best_iteration"] = fit.best_iteration
        metrics.update(band_metrics or {})
        mlflow.log_metrics({name: float(value) for name, value in metrics.items()})
        if report_text:
            mlflow.log_text(report_text, "evaluation_report.md")
        if log_model:
            # No signature: MLflow would infer station_id as a string, which is wrong. The
            # model is loaded with mlflow.lightgbm.load_model, which needs no signature.
            info = mlflow.lightgbm.log_model(
                fit.extra["model"],
                name="model",
                signature=False,
            )
            model_uri = info.model_uri
    return active.info.run_id, model_uri


@dataclass(frozen=True)
class Registration:
    version: str
    run_id: str
    promoted: bool
    reason: str


def run(
    store,
    features,
    seed,
    tracking_uri,
    config=None,
    stations=None,
    git=None,
    register=False,
):
    """Fit and log the ladder. Returns (scores, registration, report text); registration is
    None unless register is set."""
    if register:
        # Check before the slow part. Aliases and versions need a database or a server.
        if is_file_store(tracking_uri):
            raise ValueError("--register needs a tracking server or a database, not a folder")
        if features == LEVEL:
            raise ValueError(f"--register needs the {REGISTERED_VARIANT} model: use --features")
    config = config or load_pipeline_config()
    stations = stations or load_stations()
    table, manifest = read_feature_table(store, config, stations)
    results = run_ladder(table, config, stations, select_variants(features), seed)

    # Persistence defines the ratio, and it is scored on the validation rows all variants share.
    fits = {name: fit for name, (_, _, fit) in results.items()}
    val = next(iter(results.values()))[1].val
    scores = ladder.score_variants(fits, val)
    # Scoring only, on the table already in memory. The gate below keeps using the overall ratios.
    evaluation = report.evaluate(table, results, scores, manifest, config)

    # MLflow 3 refuses the local file store unless this is set. The file store is kept on
    # purpose for this step (a plain mlruns/ folder); the registry step can move to SQLite.
    ladder_done = time.perf_counter()
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)  # the first call to the server
    log.info("MLflow setup took %.1fs", time.perf_counter() - ladder_done)
    git = git or git_info()
    registration = None
    for name, (variant, datasets, fit) in results.items():
        to_register = register and name == REGISTERED_VARIANT
        run_id, model_uri = log_run(
            variant,
            datasets,
            fit,
            scores[scores["variant"] == name],
            manifest,
            config,
            seed,
            git,
            log_model=to_register,
            band_metrics=report.band_metrics(evaluation.band_scores, name),
            # The report is one text for the whole run, so it is attached to one run only.
            report_text=evaluation.text if name == REGISTERED_VARIANT else None,
        )
        if to_register:
            candidate = scores[scores["variant"] == name]
            ratios = {str(s): r for s, r in zip(candidate["station"], candidate["ratio"])}
            client = MlflowClient()
            version = registry.register_candidate(
                client, model_uri, git[0], manifest["feature_version"]
            )
            promoted, reason = registry.apply_gate(client, version, ratios)
            registration = Registration(version.version, run_id, promoted, reason)
    log.info("logging and registering took %.1fs", time.perf_counter() - ladder_done)
    return scores, registration, evaluation.text


def format_scores(scores):
    table = scores.copy()
    table["mae_cm"] = table["mae_cm"].map("{:.2f}".format)
    table["ratio"] = table["ratio"].map("{:.2f}".format)
    table["fit_seconds"] = table["fit_seconds"].map("{:.1f}".format)
    table["best_iteration"] = table["best_iteration"].map(
        lambda v: "" if pd.isna(v) else f"{int(v)}"
    )
    return table.to_string(index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", default=None, help="local folder or gs:// path")
    parser.add_argument("--features", choices=["all", LEVEL, WEATHER], default="all")
    parser.add_argument("--seed", type=int, default=ladder.DEFAULT_SEED)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument(
        "--register",
        action="store_true",
        help="register the lightgbm_weather model and promote it if it passes the gate",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    scores, registration, report_text = run(
        args.store or default_store_path(),
        args.features,
        args.seed,
        resolve_tracking_uri(args.tracking_uri),  # the address itself is never printed
        register=args.register,
    )
    print(format_scores(scores))
    print()
    print(report_text)
    if registration:
        outcome = "promoted to champion" if registration.promoted else "rejected"
        print(f"\nmodel version {registration.version} (run {registration.run_id}): {outcome}")
        print(f"reason: {registration.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
