# FlowGuard

[![CI](https://github.com/WunderlinRaphael/FlowGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/WunderlinRaphael/FlowGuard/actions/workflows/ci.yml)
[![Ingest](https://github.com/WunderlinRaphael/FlowGuard/actions/workflows/ingest.yml/badge.svg)](https://github.com/WunderlinRaphael/FlowGuard/actions/workflows/ingest.yml)
[![Freshness](https://github.com/WunderlinRaphael/FlowGuard/actions/workflows/freshness.yml/badge.svg)](https://github.com/WunderlinRaphael/FlowGuard/actions/workflows/freshness.yml)

FlowGuard forecasts the water level of the Reuss and the Schächen in canton Uri, 24 hours ahead, and turns each forecast into a risk band: low water, normal or high water. Most flood tools look only at floods. I also want to catch the other end, droughts, which get less attention. The project is part of the HSLU module MLOps (HS26). It is a live system in the feature, training and inference (FTI) style, and it runs on a schedule.

## Stations

The data comes from the Swiss Federal Office for the Environment (BAFU). I forecast three stations and use three more as inputs or only collect them. I cut the original list of six after probing the data, and `docs/data_notes.md` shows why.

| BAFU no. | Station | Role | Why |
| --- | --- | --- | --- |
| 2087 | Reuss, Andermatt | Forecast | Water level and discharge, live. Upper end of the Reuss |
| 2491 | Schächen, Bürglen | Forecast | Water level and discharge, live |
| 2056 | Reuss, Seedorf | Forecast | Water level, discharge and temperature, live. Receives the other stations |
| 2492, 2649 | Diversions at Bürglen | Input | Discharge only, follows plant operation, so no forecast |
| 2299 | Alpbach, Erstfeld | Only collected | Not live, newest values arrive a day or more late |

## Status

Milestone 2 (data and features) is done. An hourly GitHub Actions job pulls BAFU and weather data into Cloud Storage and then builds the feature table. History from 2011 for BAFU and from August 2024 for the weather forecasts is backfilled.

Milestone 3 (training) is done. A training script compares persistence, Ridge and pooled LightGBM, each with and without weather, on the validation segment and logs every run to MLflow on a hosted server (DagsHub). The LightGBM weather model is registered and becomes the `champion` only if a promotion gate says yes. A weekly workflow retrains and registers, a freshness check watches the hourly pipeline, and the champion was scored once on the test segment.

**Test result: FAIL on one criterion.** At Seedorf (2056) the champion reached 0.84 of the persistence MAE (10.03 cm against 11.96 cm); the criterion was at most 0.8. The other criteria passed: the model beat persistence at all three stations (ratio 0.84 at Seedorf, 0.71 at Andermatt, 0.92 at Bürglen), and the overall MAE at Andermatt was 2.13 cm against the limit of 3 cm. All numbers and the provenance are in [`docs/ms3_test_result.md`](docs/ms3_test_result.md).

Milestone 4 is next: the inference service, the dashboard and a refit on a rolling window with the live rows. GitHub starts the hourly job less often than hourly, and the 48-hour refetch means a run that does not start loses no data.

## Architecture

The feature pipeline, the training, the model registry (MLflow on DagsHub) and the weekly retrain are built. Only the inference service and the dashboard (dashed, grey) are planned for milestone 4.

```mermaid
flowchart LR
    subgraph sources[Sources]
        B[BAFU hydrological data<br/>GraphQL API]
        W[Open-Meteo<br/>ECMWF IFS runs]
    end

    subgraph gcs[Google Cloud Storage bucket]
        R[(raw/<br/>append-only Parquet)]
        F[(features/v1/<br/>Parquet + _manifest.json)]
    end

    subgraph fp[Feature pipeline: GitHub Actions, hourly]
        I[ingest<br/>last 48 h]
        G[hourly grid<br/>gaps stay missing]
        C[cleaning<br/>range, spike, flat]
        X[features<br/>lags, rolling, weather]
    end

    B --> I
    W --> I
    I --> R
    R --> G --> C --> X --> F

    RT[weekly retrain<br/>GitHub Actions, Tuesdays] --> T[training<br/>Ridge, pooled LightGBM,<br/>evaluation report]
    F --> T
    T -->|promotion gate| M[MLflow on DagsHub<br/>tracking + registry<br/>alias champion]
    M -.-> S[inference<br/>Cloud Run]
    F -.-> S
    S -.-> D[dashboard<br/>risk band]

    classDef planned fill:#eee,stroke:#999,color:#777,stroke-dasharray: 5 5;
    class S,D planned;
```

## How it works

- **Feature pipeline:** every hour a GitHub Actions job pulls new BAFU and weather data, builds the features and writes them as versioned Parquet files. The feature code lives once in `common/` and is used by training and inference.
- **Training pipeline:** the weekly workflow (or a manual run) reads the stored features, fits persistence, Ridge and one pooled LightGBM model for all three stations, logs every run in MLflow on DagsHub and registers the LightGBM weather model. It becomes the `champion` only if it passes the promotion gate.
- **Inference:** a service on Google Cloud Run loads the registered model, forecasts the level 24 hours ahead and shows the risk band on a dashboard (planned, milestone 4).
- **Target:** the change of the level over 24 hours in cm, added to the current level. The goal is to beat the simple baseline that tomorrow equals today at every station. At Andermatt I also aim for a mean absolute error of at most 3 cm. At Seedorf I aim for at most 80 percent of the baseline error, because the level there jumps with hydropeaking.
- **Risk bands:** low water below the station's own 10th percentile, high water above the 90th, normal in between. The percentiles come from the training period only. The bands describe high and low water relative to the station, not an official flood level.
- **Evaluation rule:** a band counts toward the success criterion only with enough separate events in the segment, otherwise it is reported only. Details in [`docs/evaluation.md`](docs/evaluation.md).
- **Split:** three separate time segments (train, validation, test), cut at the same date for all stations, never shuffled.

## Data

- **Water data:** BAFU hydrological data service (GraphQL API, no login). I use the hourly means of discharge Q and water level W, and temperature WT at Seedorf. BAFU rejects queries over 10,000 rows, so the client asks in 30-day windows. Fallbacks: BAFU's monthly bulk files, hydrodaten.admin.ch and existenz.ch.
- **Weather data:** Open-Meteo, with ECMWF forecasts as they were issued, so the model never sees a forecast that did not exist yet. Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The forecasts are aggregated into features, so the data is changed.

### Storage

All data lives in one Cloud Storage bucket (`gs://flowguard-hs26-data`) or, for local work, in the folder `data/` (not in git). The location comes from `--store` or the environment variable `FLOWGUARD_STORE`.

```
raw/bafu/ingest_date=YYYY-MM-DD/<unit>__<fetch time>__<id>.parquet
raw/weather/run_date=YYYY-MM-DD/<unit>__<fetch time>__<id>.parquet
features/v1/station=<number>/month=<YYYY-MM>/features.parquet
features/v1/_manifest.json
```

- **Raw:** append-only. Files are never overwritten, so the first backfill stays as the "before" snapshot. Every row keeps `release_state` and `fetched_at`.
- **Features:** one Parquet file per station and month, written only if its content changed. `v1` is the feature version from `config/pipeline.yaml`; a change of the feature definitions gets a new folder. The manifest records the version, build time, commit, newest raw `fetched_at`, rows per station and the cleaning flag counts. See `docs/features.md`.
- **Release state:** BAFU validates data months later, so recent rows have an empty release state and history is validated. I keep the value as the live system saw it and accept the difference between training and live.
- **Gaps:** the hourly grid keeps gaps as missing values, nothing is interpolated, and every run prints a gap report.

## Pipelines and automation

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` | every push and pull request | `uv sync --locked --group train`, ruff check and format check, pytest, and a Docker build without push |
| `ingest.yml` | every hour at minute 17 (UTC) and manual | job `ingest`: the hourly ingest into the bucket. Job `features` (after `ingest`, timeout 15 min): incremental feature build from the first day of the previous month on, into `features/v1/` |
| `backfill.yml` | manual, input `source` = `bafu` or `weather` | the resumable backfill into the bucket (timeout 5.5 h) |
| `freshness.yml` | four times a day (03:43, 09:43, 15:43, 21:43 UTC) and manual | reads the feature manifest and fails if the newest fetched data is older than 24 h (timeout 10 min) |
| `retrain.yml` | every Tuesday at 05:17 (UTC), three extra slots on 2 and 3 December 2026, and manual | trains with `--register`: ladder on validation, registers `lightgbm_weather`, applies the promotion gate, decision and evaluation report in the job summary (timeout 45 min) |
| `features.yml` | manual, optional input `since` (YYYY-MM-DD) | builds the feature table from the raw data in the bucket and writes it to `features/v1/` (timeout 30 min) |

The runner keeps nothing, everything goes to the bucket. The `features` job of `ingest.yml` is a separate job, so a failing build never turns the `ingest` job red or stops the data collection. It shares the concurrency group `features` with `features.yml` (a manual full build and the hourly build never write at the same time; a running build is never cancelled) and prints the build report to the log and the job summary. Every other workflow has its own concurrency group, so two runs of the same workflow never overlap. If a backfill stops (timeout or HTTP 429), start it again with the same source: it continues with the units that are not stored yet.

GitHub does not guarantee the schedule. A run can start late or be skipped; the 48-hour refetch of the ingest closes such gaps. The freshness check below makes a longer silence visible.

### Freshness check

`uv run python -m flowguard.features.freshness` reads the feature manifest (`features/v1/_manifest.json`) and prints the age of the newest fetched data of `bafu` and `weather`, one line per source. It exits with 1 if a source is older than the limit, has no timestamp or an unreadable one, so the run of `freshness.yml` turns red. Options: `--store` (local folder or `gs://`, default `FLOWGUARD_STORE`) and `--limit-hours`.

The limit is `freshness_limit_hours` in `config/pipeline.yaml`, 24 h. It comes from the run history of `ingest.yml` (114 runs from 28.10. to 30.11.2026): the gaps between successful runs had a median of 6.9 h, a 90th percentile of 9.7 h and a maximum of 20.1 h, and 2 of the 114 runs failed (both because of Open-Meteo). The age the check sees is at most the current gap, so 24 h was never exceeded, and a shorter limit such as 12 h would turn red about twice a month for ordinary throttling. The badges at the top show the last result of the CI, ingest and freshness workflows.

What the check cannot see:

- It is a scheduled job itself. If GitHub also skips it, the badge keeps the last result, so a long silence stays green until the next check runs.
- It measures the age of the newest fetched data in the feature table, so an upstream source that stands still for more than the limit also turns it red. That is intended, and the cause is then upstream, not the schedule.
- It shows that the manifest was updated, not that the values are correct or complete, and not which step failed. The run list in the Actions tab shows that.

## Why this stack

- **GitHub Actions** gives me the hourly schedule and the tests in the same place as the code, and it is free for this size.
- **Docker** gives the same environment on my laptop, in CI and on Cloud Run.
- **LightGBM** is a strong, fast model for tabular features and handles missing values, which happen with live data. One pooled model serves all three stations, with the station as a categorical input, and it is trained with the L1 objective because the target metric is the MAE. On the test segment the champion beat persistence at all three stations.
- **MLflow on DagsHub** tracks every training run (parameters, metrics per station and band, the feature manifest, the evaluation report) and holds the model registry with the alias `champion`. DagsHub hosts one MLflow server per repository for free and accepts a token from GitHub Actions (used by the weekly retrain) and from Cloud Run (planned for the inference service). Without `MLFLOW_TRACKING_URI` the runs go to a local `mlruns/` folder.
- **uv** gives a locked environment, so my laptop, CI and the Docker image install the same versions.
- **Parquet on Google Cloud Storage** is cheap and columnar and needs no database server.
- **Google Cloud (Cloud Run, Cloud Storage)** carries the $50 course credit.

## Known limits

- BAFU validates data only months later. The model trains mostly on validated values and runs on unchecked ones. I keep the release state of every row and report the unvalidated part of the test period separately.
- Weather forecasts as issued exist only from 2024, so the weather model trains on about 2.2 years.
- About 500 km2 of the Reuss catchment between Andermatt and Seedorf has no gauge. Weather points stand in for it.
- Three forecast stations are few, so results for single extreme events are uncertain. They show how the Reuss chain from Andermatt to Seedorf and one tributary (the Schächen at Bürglen) behave. They do not show how the model would work in other catchments, and no gauge covers the area between the stations (see above).
- Eleven weather forecast runs do not exist at Open-Meteo. For those hours the pipeline falls back to the newest earlier run, or leaves the value missing.
- The validation and test periods are quiet. Some risk bands have too few rows or episodes there, so I report them as not evaluable instead of giving a number.
- At scoring time (1 December 2026) all test labels except one row at Andermatt were unvalidated by BAFU (release state empty or 1), so the test result rests on unvalidated values. The flood band could not be evaluated on the test segment: it had 3, 3 and 1 episodes at the three stations and 4 in the pooled set, and 5 are needed.
- The weekly retrain uses the frozen split, so it trains on the same rows and only picks up corrected labels and code changes. A refit on a rolling window with the live rows is planned for MS4.
- GitHub starts the hourly job less often than hourly, in the first week about every 4 to 8 hours. Every run fetches the last 48 hours again, so a run that does not start loses no data. If BAFU has not published an hour, it stays a missing hour in the data.
- GitHub can skip a scheduled start. The weekly retrain of 1 December 2026 did not start, so the workflow has extra slots on 2 and 3 December 2026 and can always be started by hand.
- Open-Meteo sometimes answers with HTTP 429 (rate limit; the runners share IP addresses) or 503 (temporary server error). The weather client waits about 30 seconds over 5 attempts and then gives up, so the ingest run turns red and the features job of that run is skipped (it needs the ingest job). Nothing is lost: the BAFU data is stored before the weather call, and the next successful run fetches again. Measured on 30.11.2026: 2 of 114 ingest runs failed (112 succeeded), both because of Open-Meteo (one 429 on 25.11., one 503 on 11.11.). The freshness check is the safety net for a longer outage.

## Setup and run

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and, for the image, Docker.

```bash
git clone https://github.com/WunderlinRaphael/FlowGuard.git
cd FlowGuard
uv sync --locked --group train   # the train group (LightGBM, scikit-learn, MLflow) is not in the Docker image
cp .env.example .env     # optional; .env is ignored by git
```

Tests and style checks (no network and no key needed):

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

### Try it in a few minutes (no Google login)

This fetches a short recent history into the local folder `data/`, runs one ingest and builds the features. It needs internet but no key and no login. Use dates about 10 days (BAFU) and 5 days (weather) back; the example is for 3 November 2026. The weather features need three days of runs before the first hour, so a shorter range gives almost no weather columns.

```bash
uv run python -m flowguard.features.backfill --bafu-start 2026-10-24 --weather-start 2026-10-29
uv run python -m flowguard.features.ingest
uv run python -m flowguard.features.build
```

This took about 1.5 minutes in total (backfill about 1 minute). On 3 November the build printed 251 rows per forecast station, 226 of them with a target and 60 with weather features. The counts grow every day, so expect higher numbers later; on 5 November it printed 302, 277 and 111. The first line of the build output shows the feature version. Make sure `FLOWGUARD_STORE` is not set to a `gs://` path in `.env`. To start over, delete `data/`.

### Storage location and Google Cloud login

The commands below write to `data/` by default. To use the bucket instead, set `FLOWGUARD_STORE=gs://flowguard-hs26-data` in `.env` (or pass `--store`). Google Cloud storage uses your application default credentials, so log in once:

```bash
gcloud auth application-default login
```

Alternatively set `GOOGLE_APPLICATION_CREDENTIALS` to the path of a service account key file. Reading and writing the bucket needs a role on it; ask the project owner. Without a login, work with the local folder.

### Commands

Data probes (need internet, no key). They print to the terminal and store nothing:

```bash
uv run python scripts/probe_bafu.py      # BAFU stations, gaps, release states, takes a few minutes
uv run python scripts/probe_weather.py   # Open-Meteo runs, delay, request counts
```

`probe_weather.py --poll --cycles 3` waits for the next model runs and measures their delay, which takes hours.

Fetch raw hourly values from BAFU (UTC datetimes, nothing is stored):

```python
from datetime import UTC, datetime
from flowguard.common.stations import load_stations
from flowguard.features.bafu_client import BafuClient

rows = BafuClient().fetch_stations(
    load_stations(), datetime(2026, 10, 19, tzinfo=UTC), datetime(2026, 10, 20, tzinfo=UTC)
)
```

Run it with `uv run python`. Each row is a dict with station, timestamp, parameter, value, unit, release_state and fetched_at.

Turn the raw rows into a regular hourly UTC grid and print the gap report (nothing is stored). Gaps stay missing, nothing is filled:

```python
from flowguard.features.gap_report import format_report, gap_report
from flowguard.features.hourly_grid import build_hourly_grid

result = build_hourly_grid(rows)  # result.grid is a pandas DataFrame, result.duplicates a count
print(format_report(gap_report(result.grid, result.duplicates)))
```

Fetch raw weather from Open-Meteo (no key, nothing is stored). The settings come from `config/pipeline.yaml`. `select_run` picks the forecast run that was available for the origin hour `t`, from `t` and the config only:

```python
from datetime import UTC, datetime, timedelta
from flowguard.common.pipeline_config import load_pipeline_config
from flowguard.features.weather_client import WeatherClient, select_run

config = load_pipeline_config()
t = datetime(2026, 10, 21, 10, tzinfo=UTC)
run = select_run(t, as_of_offset=config.as_of_offset, min_run_age=config.min_run_age)

client = WeatherClient()
forecast = client.fetch_run(config.weather_points, run)  # 48 h run, hour 0 left out
observed = client.fetch_observed(
    config.weather_points, t - timedelta(hours=72), t + timedelta(hours=1)
)
```

Each row is a dict with point, valid_time, run_start (empty for observed hours), parameter, value, unit and fetched_at.

Store raw data (append-only Parquet, see Storage above). `--store` takes a local folder or a `gs://` URI. Both commands need internet, no key:

```bash
uv run python -m flowguard.features.backfill --dry-run   # request counts, fetches nothing
uv run python -m flowguard.features.backfill             # BAFU from 2011-01-01, weather runs from 07.08.2024
uv run python -m flowguard.features.ingest               # last 48 h of BAFU, new weather runs, gap report
```

The backfill is resumable: it skips what is already stored, so after an error or a stop (Ctrl+C) run the same command again. The full BAFU backfill takes about 75 minutes, the weather backfill about an hour. Options: `--limit N` (at most N requests per source), `--source bafu|weather|all`, `--bafu-start` and `--weather-start` (YYYY-MM-DD, override `config/pipeline.yaml`, for small tests). The ingest can be run as often as you like: it writes only new or changed BAFU rows and weather runs that are not stored yet.

Build the feature table from the raw store (see `docs/features.md`). `--store` and `FLOWGUARD_STORE` work as above:

```bash
uv run python -m flowguard.features.build                      # full build (about 25 s for the local history)
uv run python -m flowguard.features.build --since 2026-10-01   # only the months from October 2026 on
```

Compare the model ladder on the validation segment (needs the feature table, see above; the test segment is never read here). Results go to the MLflow server in `MLFLOW_TRACKING_URI` if it is set, otherwise to the local folder `mlruns/` (not in git; `uv run mlflow ui` shows it). `--tracking-uri` overrides both:

```bash
uv run python -m flowguard.training.train --store gs://flowguard-hs26-data   # or a local folder
uv run python -m flowguard.training.train --features weather                  # level, weather or all (default)
```

It fits persistence, Ridge (level and weather features) and pooled LightGBM (level on all history, level on the weather period only, weather) and prints the validation MAE in cm per station, the ratio to persistence, the fit time and the early-stopping iteration. LightGBM stops early on the validation segment, so its validation score is slightly optimistic. About a minute on local files. On macOS LightGBM needs `brew install libomp`.

The validation segment is used for early stopping and for choosing the model (the promotion gate compares validation ratios). The training code never reads the test segment; it is scored once, after the choice, by the test scoring below.

Every run logs the feature manifest (`_manifest.json`) next to its metrics.

#### Reproduce a run

From a fresh clone:

```bash
git clone https://github.com/WunderlinRaphael/FlowGuard.git
cd FlowGuard
uv sync --locked --group train
export FLOWGUARD_STORE=gs://flowguard-hs26-data   # or a local folder that holds the full feature table
uv run --group train python -m flowguard.training.train
```

Training needs the full feature table (history from 2011), either from the bucket (Google Cloud login, see above) or from a local `data/` built with the backfill and the build command. The MLflow login comes from the environment variables `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (names in `.env.example`). If `MLFLOW_TRACKING_URI` is not set, the runs go to the local folder `mlruns/` (`uv run mlflow ui` shows it). `--tracking-uri` overrides both.

What is fixed:

- The seed, 42 (option `--seed`), and the model parameters in `src/flowguard/training/ladder.py`.
- The split dates in `config/pipeline.yaml`: train until 2026-03-15, validation until 2026-06-15, test until 2026-10-01, embargo 24 h. A test pins them.
- The package versions, through `uv.lock`.
- Every run logs the feature manifest (`_manifest.json`: feature version, build time, newest fetched data, code version) and the tags `git_commit`, `git_dirty` and `feature_version`.

The same code, the same locked environment and the same feature table give the same scores. I checked this on 1 December 2026 with two consecutive runs on the same local table: all metrics were identical, apart from the fit time. The feature table can change between two runs, because corrected labels from BAFU and new rows are written into it. The manifest of a run shows which table it used.

#### Register a model

```bash
uv run --group train python -m flowguard.training.train --store gs://flowguard-hs26-data --register
```

`--register` runs the ladder as above and additionally logs the `lightgbm_weather` model in its run, registers it as a new version of `flowguard-water-level` (tags `git_commit`, `feature_version`) and applies the promotion gate. It needs a tracking server (variables in `.env.example`) or a database, not the local folder. The gate sets the alias `champion` on the new version only if both rules hold:

- The model beats persistence at every station (ratio below 1).
- If a champion exists: the mean ratio over the three stations is not worse than the champion's, and no station is worse than the champion's by more than 0.05.

Without a champion only the first rule counts. The decision and its reason are printed and stored as tags (`gate_decision`, `gate_reason`) on the version. A rejected version stays registered without the alias.

Loading contract: the model is loaded with `mlflow.lightgbm.load_model("models:/flowguard-water-level@champion")`. The caller builds `station_id` as a `Categorical` with the fixed station list and takes the column order from the model's feature names. `mlflow.pyfunc` is not used because its schema enforcement rejects the categorical column.

#### Evaluation report

Every training run builds a report on the validation segment (`training/report.py`, rules in [`docs/evaluation.md`](docs/evaluation.md)). It is printed after the score table and attached to the `lightgbm_weather` run as `evaluation_report.md`. The report contains:

- the feature version and the newest fetch times of the data it was computed from, and the share of unvalidated validation labels per station;
- the ratio to persistence per variant, station and band (low, normal, flood), with rows and episodes;
- the MAE per band for `lightgbm_weather`;
- the same scores for rows with a validated and an unvalidated label (release state 2 or 3 against empty or 1);
- one table with and without weather per station and band: `ridge_level` against `ridge_weather`, `lightgbm_level` and `lightgbm_level_era` against `lightgbm_weather`.

"Not evaluable" means the band has no rows, or low and flood have fewer than 5 separate episodes (and the pooled set of the three stations has fewer too). Such a band has rows, episodes and a reason but no MAE and no ratio, and does not count toward the success criterion. "Pooled" means the band is scored over the rows of all three stations, because a single station has too few episodes. A pooled band is dominated by the station with the most rows, and a station with no rows of its own in a pooled band shows no score. `rows` in the tables is always the station's own row count. The release state is the one BAFU reported when the row was fetched, so rows that count as unvalidated may have been validated by now. Most validation scores rest on labels that BAFU has not validated yet, so they are read with that share in mind. High water is judged by the flood band; there is no separate metric for the largest rises.

Each variant run also logs `mae_cm_<station>_<band>` and `ratio_<station>_<band>` for evaluable bands (pooled bands once as `mae_cm_pooled_<band>`, `ratio_pooled_<band>`). The promotion gate keeps using the overall `ratio_<station>`.

#### Test scoring

`uv run --group train python -m flowguard.training.score_test` scores the champion (`flowguard-water-level@champion`) and persistence once on the test segment (15.06. to 01.10.2026, [`docs/evaluation.md`](docs/evaluation.md)). No other variant is scored on the test segment. It reads the feature table up to the end of the test segment (training still stops at the end of validation), loads the champion with `mlflow.lightgbm.load_model`, and computes the overall MAE and ratio per station, the band scores and the validated/unvalidated split with the functions of the evaluation report. It then states PASS or FAIL for the overall success criterion, quoting the criterion from `docs/evaluation.md`.

The result is written to `docs/ms3_test_result.md` with the provenance (champion version and run, training commit and feature manifest, manifest at scoring time, code commit, date) and logged as one run in the MLflow experiment `flowguard-test`. Nothing from the test segment is printed before the file exists. While the file exists the command refuses to score again; there is no option to overwrite it.

`--check` verifies the setup without scoring: it prints the test row count per station, the champion version and run, the manifests and the code commit, and checks that the model's feature names, their order and the station list match the table. It computes no MAE, ratio or prediction and writes no file.

```bash
uv run --group train python -m flowguard.training.score_test --check --store gs://flowguard-hs26-data
```

It needs the MLflow login in the environment (see `.env.example`).

#### Weekly retrain

`retrain.yml` runs `--register` every Tuesday at 05:17 UTC and by hand (`gh workflow run retrain.yml`). The job syncs the locked environment with the `train` group, logs in to Google Cloud with `GCP_SA_KEY`, runs `python -m flowguard.training.train --store gs://flowguard-hs26-data --register` (timeout 45 min, concurrency group `retrain`) and writes the decision, the version number and the run id plus the score table and the evaluation report to the job summary. A rejected candidate is a valid result and leaves the job green; a failed login, network call or registry call fails it. The MLflow login is set on the training step only: variable `MLFLOW_TRACKING_URI`, variable `DAGSHUB_USER` (user name) and secret `DAGSHUB_TOKEN`, set under Settings > Secrets and variables > Actions. GitHub runs scheduled workflows only from the default branch. The scheduled start of 1 December 2026 was skipped, so extra slots were added on 2 and 3 December 2026. GitHub may start scheduled runs late or skip them, so the run history in the Actions tab is the record of what actually ran.

### Docker

The image runs the hourly ingest by default. The backfill runs from the same image by changing the entry point. The ingest example fetches live data into ./data.

```bash
docker build -t flowguard .
docker run --rm -v "$PWD/data:/app/data" flowguard --store data
docker run --rm -v "$PWD/data:/app/data" --entrypoint python flowguard -m flowguard.features.backfill --dry-run
```

### Secrets and settings

No secret is stored in the repository. `.env.example` lists the variable names only (`FLOWGUARD_STORE`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`); a real `.env` stays local and is ignored by git. The workflows need these entries in the repository settings (Settings > Secrets and variables > Actions):

| Name | Type | Content |
| --- | --- | --- |
| `GCP_SA_KEY` | secret | JSON key of the service account that may write to the bucket |
| `FLOWGUARD_STORE` | variable | bucket URI, `gs://flowguard-hs26-data` |
| `GCP_PROJECT` | variable | Google Cloud project ID, `flowguard-hs26` |
| `MLFLOW_TRACKING_URI` | variable | address of the MLflow server (retrain) |
| `DAGSHUB_USER` | variable | user name for the MLflow server (retrain) |
| `DAGSHUB_TOKEN` | secret | access token for the MLflow server (retrain) |

Nothing else is needed in the repository to clone, test and build.

## Project layout

| Path | Content |
| --- | --- |
| `src/flowguard/common/` | Station list loader (`stations.py`), pipeline settings loader (`pipeline_config.py`), append-only raw store (`raw_store.py`), range, spike and flat-line checks with a causal mode for features (`cleaning.py`), chronological split with embargo (`split.py`), evaluation rules (`evaluation.py`), lag and rolling features per target station (`features.py`, W and Q of the station, its upstream slots and the diversion flows, plus the 24 h target), weather composite series and weather features per catchment point from the stored model runs (`weather_features.py`), the joined feature table (`feature_table.py`) |
| `src/flowguard/features/` | BAFU GraphQL client (`bafu_client.py`), Open-Meteo weather client (`weather_client.py`), hourly grid (`hourly_grid.py`), gap report (`gap_report.py`), backfill command (`backfill.py`), hourly ingest command (`ingest.py`), feature table storage and manifest (`feature_store.py`), feature build command (`build.py`), freshness check (`freshness.py`) |
| `src/flowguard/training/` | Feature table loader and train and validation sets (`data.py`), model ladder (`ladder.py`), training command with MLflow logging (`train.py`), risk bands and episode counts (`bands.py`), evaluation report per band, label state and weather (`report.py`), one-off test scoring of the champion (`score_test.py`), model registry and promotion gate (`registry.py`) |
| `src/flowguard/inference/` | Planned, empty for now |
| `config/` | `stations.yaml`: stations, roles, parameters and upstream mapping. `pipeline.yaml`: start dates, as-of rule, weather points, cleaning thresholds, split dates, evaluation rules and feature version |
| `scripts/` | One-off probes of the BAFU and Open-Meteo APIs and the baseline analysis behind `docs/eda_notes.md` |
| `data/` | Local copy of the store (`raw/`, `features/`), not in git |
| `tests/` | Unit tests and recorded BAFU and Open-Meteo responses (`fixtures/`) |
| `docs/` | [`data_notes.md`](docs/data_notes.md) (probe results, cleaning thresholds, fallback sources), [`features.md`](docs/features.md) (feature catalogue, storage, versioning), [`eda_notes.md`](docs/eda_notes.md) (persistence baseline, event counts, travel time), [`evaluation.md`](docs/evaluation.md) (success criterion, band evaluation rule), [`ms3_test_result.md`](docs/ms3_test_result.md) (the one-off test scoring of the champion), [`proposal.pdf`](docs/proposal.pdf); [`ms2_summary.pdf`](docs/ms2_summary.pdf) |
| `notebooks/`, `ui/` | Planned, empty for now |
| `.github/workflows/` | `ci.yml`, `ingest.yml`, `backfill.yml`, `features.yml`, `freshness.yml`, `retrain.yml` |
| `Dockerfile`, `.dockerignore` | Two-stage image (python:3.12-slim, uv, non-root user), default command is the ingest |
| `pyproject.toml`, `uv.lock` | Dependencies, pinned |
| `.env.example` | Template for environment variables (`FLOWGUARD_STORE` and the three MLflow server variables) |

## Related work

Four earlier projects from the KTH course ID2223 work on similar problems. The UK flooding project (2023/24) is a batch system with a dashboard on the national flood-monitoring data. The Stockholm streamflow project (2022/23) predicts streamflow at three locations with XGBoost, using SMHI data and Open-Meteo weather, and runs on Modal and Hopsworks. "Predicting Water Levels" (2025/26) forecasts daily lake levels with one tree model per lake, from lagged levels and weather at surrounding points. "Global River Flooding Prediction" (2025/26) classifies flood danger with logistic regression on streamed data.

FlowGuard differs in five ways. It forecasts hourly and 24 hours ahead, not daily. It works on a connected gauge network: measured upstream gauges and a diversion flow feed the forecast stations in one pooled model. It scores the high and the low water band against a persistence baseline (tomorrow equals today), so a result only counts if it beats that. It uses weather forecasts as they were issued at the time of the prediction, so no later information leaks into training. And the split, the embargo and the BAFU release state are documented in `docs/`. I do not claim trend features or a chronological split as new, they are standard.
