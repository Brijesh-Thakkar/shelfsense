"""Command line: python -m shelfsense_pipeline.features list|measure"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import polars as pl

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.features.build import build_features
from shelfsense_pipeline.features.panel import make_panel
from shelfsense_pipeline.features.requests import training_requests
from shelfsense_pipeline.features.settings import (
    FEATURE_SETTINGS,
    FeatureSettings,
    load_feature_settings,
)

# No feature needs them, and they are most of the data.
HOURLY = ("hours_sale", "hours_stock_status")


def run_list(settings: FeatureSettings, _: argparse.Namespace) -> None:
    for family, listed in settings.features.items():
        print(f"{family} ({len(listed)})")
        for name, text in listed.items():
            print(f"  {name}: {text}")
    print(f"Total: {len(settings.descriptions)} features, at most {settings.max_features} allowed")


def run_measure(settings: FeatureSettings, options: argparse.Namespace) -> None:
    """Build every training row of `train` once, report the cost, and save nothing."""
    started = perf_counter()
    rows = open_split("train", load_manifest(options.manifest), options.raw)
    rows = rows.select(pl.exclude(HOURLY))
    panel = make_panel(rows, rows)
    requests = training_requests(panel, settings)
    loaded = perf_counter()
    found = build_features(panel, requests, settings)
    ended = perf_counter()
    # Linux counts the peak in units of 1024 bytes.
    peak = getrusage(RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    dates = requests["as_of"].unique().sort().to_list()
    print(f"Built {found.height:,} rows with {len(settings.descriptions)} features")
    print(f"  as_of dates: {len(dates)}, from {dates[0]} to {dates[-1]}")
    print(f"  loading took {loaded - started:.1f} seconds, building {ended - loaded:.1f} seconds")
    print(f"  peak memory: {peak:.2f} GB")
    values = found.select(list(settings.descriptions))
    missing = values.select(pl.all().is_nan().mean()).unpivot().filter(pl.col("value") > 0)
    print("  share of missing values, where there are any:")
    for name, share in missing.iter_rows():
        print(f"    {name}: {share:.1%}")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.features",
        description="List the features, or measure what it costs to build them.",
    )
    commands = {"list": run_list, "measure": run_measure}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--config", type=Path, default=FEATURE_SETTINGS)
    options = parser.parse_args(arguments)

    try:
        commands[options.command](load_feature_settings(options.config), options)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
