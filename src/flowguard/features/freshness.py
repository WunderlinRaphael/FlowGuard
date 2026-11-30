"""Freshness check: how old is the newest fetched data in the feature manifest?

    uv run python -m flowguard.features.freshness [--store <path or gs://...>] [--limit-hours N]

Prints one line per source (bafu, weather) and exits with 1 if a source is older than the
limit, has no timestamp or has an unreadable one. The manifest is written by the features job
after every successful ingest, so a skipped or failing schedule shows up as a growing age.
"""

import argparse
import sys
from datetime import UTC, datetime, timedelta

from flowguard.common.pipeline_config import load_pipeline_config
from flowguard.common.raw_store import STORE_ENV, RawStore, default_store_path
from flowguard.features.feature_store import FeatureStore

SOURCES = ("bafu", "weather")


def source_status(value, now, limit):
    """(status, age) of one timestamp. Status: ok, stale, missing or malformed."""
    if value is None:
        return "missing", None
    try:
        fetched = datetime.fromisoformat(str(value))
    except ValueError:
        return "malformed", None
    # A time without a zone cannot be compared with the current time.
    if fetched.tzinfo is None:
        return "malformed", None
    age = now - fetched
    return ("stale" if age > limit else "ok"), age


def check_manifest(manifest, now, limit):
    """Lines to print and whether every source is fresh. Pure: the clock is an argument."""
    fetched = manifest.get("newest_fetched_at") or {}
    lines, all_ok = [], True
    for source in SOURCES:
        status, age = source_status(fetched.get(source), now, limit)
        all_ok &= status == "ok"
        hours = "" if age is None else f"{age / timedelta(hours=1):.1f} h old, "
        lines.append(f"{source}: {hours}limit {limit / timedelta(hours=1):g} h, {status}")
    return lines, all_ok


def main(argv=None, now=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--store",
        default=default_store_path(),
        help=f"local folder or gs:// URI (default: ${STORE_ENV}, else data)",
    )
    parser.add_argument(
        "--limit-hours",
        type=float,
        default=None,
        help="oldest allowed age in hours (default: freshness_limit_hours in config/pipeline.yaml)",
    )
    args = parser.parse_args(argv)

    config = load_pipeline_config()
    limit = timedelta(hours=args.limit_hours) if args.limit_hours else config.freshness_limit
    raw = RawStore(args.store)
    manifest = FeatureStore(raw.fs, raw.root, config.feature_version).read_manifest()
    if manifest is None:
        print("no feature manifest found")
        return 1
    lines, ok = check_manifest(manifest, now or datetime.now(UTC), limit)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
