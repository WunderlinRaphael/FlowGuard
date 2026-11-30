"""Evaluation report: scores per risk band, per label state, and with and without weather.

Pure functions on validation rows and predictions, no MLflow and no files. The band rule is the
one in docs/evaluation.md and lives in bands.py; this module only scores the rows it selects.
The segment is a parameter (default validation), so the same functions score the test segment later.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from flowguard.common.split import VAL, assign_segments
from flowguard.training import bands
from flowguard.training.bands import BANDS, RARE_BANDS

# Release states that count as validated (docs/data_notes.md: 2 = validated, 3 = definitive).
# An empty state (recent values) and 1 (provisional) count as not validated.
VALIDATED_STATES = ("2", "3")
STATE_GROUPS = ("validated", "unvalidated")

# (without weather, with weather). lightgbm_level_era has the same training rows as the weather model.
WEATHER_PAIRS = (
    ("ridge_level", "ridge_weather"),
    ("lightgbm_level", "lightgbm_weather"),
    ("lightgbm_level_era", "lightgbm_weather"),
)


@dataclass(frozen=True)
class Evaluation:
    band_scores: pd.DataFrame
    label_shares: pd.DataFrame
    state_scores: pd.DataFrame
    comparison: pd.DataFrame
    text: str


def band_frames(table, config):
    """{station: DataFrame indexed by t with w, y_delta_cm, segment}, the input of bands.band_report."""
    segments = assign_segments(pd.DatetimeIndex(table["t"].unique()), config.split)
    frames = {}
    for station in sorted(table["station_id"].unique()):
        part = table[table["station_id"] == station].set_index("t")
        frames[station] = pd.DataFrame(
            {
                "w": part["w_now"],
                "y_delta_cm": part["y_delta_cm"],
                "segment": part.index.map(segments),
            }
        )
    return frames


def row_bands(frames):
    """Band of every origin hour, indexed by (station, t). Limits from the train rows only."""
    parts = []
    for station, frame in frames.items():
        low, high = bands.band_thresholds(frame["w"], frame["segment"])
        band = bands.assign_band(frame["w"], low, high)
        band.index = pd.MultiIndex.from_product([[station], band.index], names=["station", "t"])
        parts.append(band)
    return pd.concat(parts)


def validation_rows(val, predictions, band_of_row):
    """One row per validation row: station, t, target, label state, band and one column per variant.

    val is the validation Dataset; predictions maps a variant name to its prediction array in the
    order of val. The band is matched by (station, t), never by position.
    """
    rows = pd.DataFrame(
        {
            "station": val.station_id.to_numpy(),
            "t": val.t.to_numpy(),
            "y": val.y.to_numpy(),
            "state": val.y_state.to_numpy() if val.y_state is not None else None,
        }
    )
    if rows.duplicated(["station", "t"]).any():
        raise ValueError("Duplicate (station, t) in the validation rows")
    keys = pd.MultiIndex.from_frame(rows[["station", "t"]])
    if not keys.isin(band_of_row.index).all():
        raise ValueError("Validation rows that are not in the feature table")
    # A row whose W at t is missing has no band; like in bands.band_report it is not in any band.
    rows["band"] = band_of_row.reindex(keys).to_numpy()
    for name, prediction in predictions.items():
        if len(prediction) != len(rows):
            raise ValueError(f"{name}: {len(prediction)} predictions for {len(rows)} rows")
        rows[name] = np.asarray(prediction, dtype=float)
    return rows


def _mae(rows, variant):
    """(MAE of the variant, MAE of persistence) in cm on these rows; persistence predicts 0."""
    return (rows[variant] - rows["y"]).abs().mean(), rows["y"].abs().mean()


def _reason(info, evaluation):
    if info["rows"] == 0:
        return "no rows"
    if info["band"] not in RARE_BANDS:
        return ""
    reason = f"{info['episodes']} episodes, {evaluation.min_episodes_per_band} needed"
    if evaluation.pool_thin_bands:
        reason += f"; pooled set {info['pooled_episodes']}"
    return reason


def score_by_band(rows, variants, band_table, evaluation, segment=VAL):
    """MAE and ratio to persistence per variant, station and band.

    band_table is the result of bands.band_report. A band that is not evaluable keeps rows,
    episodes and a reason, and has no MAE and no ratio. A pooled band is scored once over the
    rows of all stations (row-weighted). Stations with rows of their own in that band show the
    pooled numbers in mae_cm and ratio; a station with 0 rows shows none (reason "no rows"). The
    pooled score itself is in pooled_mae_cm and pooled_ratio on every row of a pooled band.
    """
    out = []
    for _, info in band_table[band_table["segment"] == segment].iterrows():
        own = rows[(rows["station"] == info["station"]) & (rows["band"] == info["band"])]
        # Rows of the band in this segment must be the rows bands.py counted.
        if len(own) != info["rows"]:
            raise ValueError(f"Row count differs from the band report for {info['station']}")
        selected = rows[rows["band"] == info["band"]] if info["pooled"] else own
        for variant in variants:
            mae = ratio = np.nan
            if info["evaluable"]:
                mae, persistence = _mae(selected, variant)
                ratio = mae / persistence if persistence > 0 else np.nan
            # The pooled score is kept as it is; a station without rows of its own does not show it.
            own_mae, own_ratio = (mae, ratio) if info["rows"] > 0 else (np.nan, np.nan)
            reason = "" if info["evaluable"] else _reason(info, evaluation)
            if info["rows"] == 0:
                reason = "no rows"
            out.append(
                {
                    "variant": variant,
                    "station": info["station"],
                    "band": info["band"],
                    "rows": info["rows"],
                    "episodes": info["episodes"],
                    "evaluable": bool(info["evaluable"]),
                    "pooled": bool(info["pooled"]),
                    "reason": reason,
                    "mae_cm": own_mae,
                    "ratio": own_ratio,
                    "pooled_mae_cm": mae if info["pooled"] else np.nan,
                    "pooled_ratio": ratio if info["pooled"] else np.nan,
                }
            )
    return pd.DataFrame(out)


def label_shares(rows):
    """Per station: validation rows and the share with an unvalidated label."""
    validated = rows["state"].isin(VALIDATED_STATES)
    grouped = (~validated).groupby(rows["station"])
    return pd.DataFrame(
        {
            "rows": grouped.size(),
            "unvalidated_rows": grouped.sum(),
            "unvalidated_share": grouped.mean(),
        }
    ).reset_index(names="station")


def score_by_state(rows, variants, evaluation):
    """MAE and ratio per variant, station, label group and band.

    The band rule applies inside each group: low and flood need the minimum number of episodes
    (same gap), the normal band needs rows. Groups are never pooled.
    """
    validated = rows["state"].isin(VALIDATED_STATES)
    out = []
    for station in sorted(rows["station"].unique()):
        for group, in_group in (("validated", validated), ("unvalidated", ~validated)):
            for band in BANDS:
                part = rows[(rows["station"] == station) & in_group & (rows["band"] == band)]
                episodes = bands.count_episodes(part["t"], evaluation.episode_gap)
                if band in RARE_BANDS:
                    ok = episodes >= evaluation.min_episodes_per_band
                    reason = f"{episodes} episodes, {evaluation.min_episodes_per_band} needed"
                else:
                    ok = len(part) > 0
                    reason = ""
                if len(part) == 0:
                    reason = "no rows"
                for variant in variants:
                    mae = ratio = np.nan
                    if ok:
                        mae, persistence = _mae(part, variant)
                        ratio = mae / persistence if persistence > 0 else np.nan
                    out.append(
                        {
                            "variant": variant,
                            "station": station,
                            "group": group,
                            "band": band,
                            "rows": len(part),
                            "episodes": episodes,
                            "evaluable": ok,
                            "reason": "" if ok else reason,
                            "mae_cm": mae,
                            "ratio": ratio,
                        }
                    )
    return pd.DataFrame(out)


def weather_comparison(band_scores, scores):
    """Without and with weather side by side, per station and band ("all" = overall).

    Only pairs where both variants were scored appear. ratio_change is with minus without
    weather, so a negative value means weather helps.
    """
    overall = scores.rename(columns={"val_rows": "rows"}).assign(
        band="all", episodes=np.nan, evaluable=True, pooled=False, reason=""
    )
    columns = [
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
    both = pd.concat([overall[columns], band_scores[columns]], ignore_index=True)
    present = set(both["variant"])
    out = []
    for without, with_weather in WEATHER_PAIRS:
        if without not in present or with_weather not in present:
            continue
        a = both[both["variant"] == without].set_index(["station", "band"])
        b = both[both["variant"] == with_weather].set_index(["station", "band"])
        for key in a.index:
            out.append(
                {
                    "without": without,
                    "with": with_weather,
                    "station": key[0],
                    "band": key[1],
                    "rows": a.loc[key, "rows"],
                    "evaluable": a.loc[key, "evaluable"],
                    "pooled": a.loc[key, "pooled"],
                    "mae_without": a.loc[key, "mae_cm"],
                    "mae_with": b.loc[key, "mae_cm"],
                    "ratio_without": a.loc[key, "ratio"],
                    "ratio_with": b.loc[key, "ratio"],
                    "ratio_change": b.loc[key, "ratio"] - a.loc[key, "ratio"],
                }
            )
    return pd.DataFrame(out)


def band_metrics(band_scores, variant):
    """MLflow metrics of one variant for evaluable bands: per station, pooled bands once."""
    metrics = {}
    mine = band_scores[(band_scores["variant"] == variant) & band_scores["evaluable"]]
    for _, row in mine.iterrows():
        if row["pooled"]:
            owner, mae, ratio = "pooled", row["pooled_mae_cm"], row["pooled_ratio"]
        else:
            owner, mae, ratio = row["station"], row["mae_cm"], row["ratio"]
        metrics[f"mae_cm_{owner}_{row['band']}"] = float(mae)
        metrics[f"ratio_{owner}_{row['band']}"] = float(ratio)
    return metrics


def format_table(frame, **formats):
    shown = frame.copy()
    for column, template in formats.items():
        shown[column] = shown[column].map(lambda v, t=template: "" if pd.isna(v) else t.format(v))
    return shown.to_string(index=False)


def format_report(
    manifest,
    shares,
    band_scores,
    state_scores,
    comparison,
    evaluation,
    no_band=0,
    segment="validation",
):
    """The report as markdown text. comparison=None leaves out the weather section.

    segment is the word used in the headings: "validation" or "test".
    """
    lines = [f"# Evaluation report ({segment} segment)", ""]
    lines.append(f"Feature version: {manifest['feature_version']}, built {manifest['built_at']}")
    fetched = manifest["newest_fetched_at"]
    lines.append(
        f"Newest data fetched: BAFU {fetched.get('bafu')}, weather {fetched.get('weather')}"
    )
    unvalidated = ", ".join(f"{r.station} {r.unvalidated_share:.0%}" for r in shares.itertuples())
    lines.append(f"Unvalidated {segment} labels per station: {unvalidated}")
    no_band = int(no_band)
    if no_band:
        lines.append(
            f"{segment.capitalize()} rows without a band (W at t missing): {no_band}, not in any band."
        )
    lines.append(
        f"Most {segment} scores rest on labels BAFU has not validated yet (release state empty or 1)."
    )
    lines += [
        "",
        "How to read: ratio = MAE of the model / MAE of persistence (below 1 beats persistence).",
        (
            f"A band is 'not evaluable' with fewer than {evaluation.min_episodes_per_band} separate "
            "episodes (low and flood) or no rows; it then has no MAE and no ratio. 'pooled' = "
            "scored over the rows of all three stations. 'rows' is always the station's own row "
            "count, so a station with 0 rows in a pooled band shows no MAE and no ratio. "
            "High water is judged by the flood band."
        ),
        "",
        "## Ratio to persistence per band",
        "",
    ]
    key = ["station", "band"]
    ratios = band_scores.set_index([*key, "variant"])["ratio"].unstack("variant")
    info = band_scores.drop_duplicates(key).set_index(key)[
        ["rows", "episodes", "evaluable", "pooled", "reason"]
    ]
    wide = info.join(ratios).reset_index()
    variants = [c for c in wide.columns if c in set(band_scores["variant"])]
    lines += ["```", format_table(wide, **{v: "{:.2f}" for v in variants}), "```", ""]

    lines += ["## MAE in cm per band, lightgbm_weather", ""]
    best = band_scores[band_scores["variant"] == "lightgbm_weather"]
    if len(best):
        cols = ["station", "band", "rows", "evaluable", "pooled", "reason", "mae_cm", "ratio"]
        lines += ["```", format_table(best[cols], mae_cm="{:.2f}", ratio="{:.2f}"), "```", ""]

    lines += ["## Validated and unvalidated labels", ""]
    lines += ["```", format_table(shares, unvalidated_share="{:.0%}"), "```", ""]
    shown = state_scores[state_scores["variant"] == "lightgbm_weather"]
    if len(shown):
        cols = [
            "station",
            "group",
            "band",
            "rows",
            "episodes",
            "evaluable",
            "reason",
            "mae_cm",
            "ratio",
        ]
        lines += ["lightgbm_weather, rule applied per group and band:", ""]
        lines += ["```", format_table(shown[cols], mae_cm="{:.2f}", ratio="{:.2f}"), "```", ""]

    if comparison is not None:
        lines += ["## With and without weather", ""]
        if len(comparison):
            lines += [
                "```",
                format_table(
                    comparison,
                    mae_without="{:.2f}",
                    mae_with="{:.2f}",
                    ratio_without="{:.2f}",
                    ratio_with="{:.2f}",
                    ratio_change="{:+.2f}",
                ),
                "```",
            ]
        else:
            lines.append(
                "Not available: needs both a level and a weather variant (use --features all)."
            )
    return "\n".join(lines) + "\n"


def evaluate(table, results, scores, manifest, config, segment=VAL):
    """Build every table and the text. results: {name: (Variant, Datasets, Fit)} of one run.

    All variants score the same validation rows; this is checked, not assumed.
    """
    frames = band_frames(table, config)
    band_table = bands.band_report(frames, config.evaluation)
    reference = next(iter(results.values()))[1].val
    predictions = {}
    for name, (_, datasets, fit) in results.items():
        val = datasets.val
        if not (val.station_id.equals(reference.station_id) and val.t.equals(reference.t)):
            raise ValueError(f"{name} was scored on different validation rows")
        predictions[name] = fit.prediction
    rows = validation_rows(reference, predictions, row_bands(frames))
    variants = list(predictions)
    band_scores = score_by_band(rows, variants, band_table, config.evaluation, segment)
    shares = label_shares(rows)
    state_scores = score_by_state(rows, variants, config.evaluation)
    comparison = weather_comparison(band_scores, scores)
    text = format_report(
        manifest,
        shares,
        band_scores,
        state_scores,
        comparison,
        config.evaluation,
        no_band=rows["band"].isna().sum(),
    )
    return Evaluation(band_scores, shares, state_scores, comparison, text)
