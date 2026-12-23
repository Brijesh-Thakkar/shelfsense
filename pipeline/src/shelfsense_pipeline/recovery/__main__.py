"""Command line: python -m shelfsense_pipeline.recovery recover|pattern|nights --cutoff DAY"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np
import polars as pl

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, load_settings
from shelfsense_pipeline.recovery.groups import CATEGORY, DAY_TYPES, make_groups
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.method import to_table
from shelfsense_pipeline.recovery.pattern import learn_pattern
from shelfsense_pipeline.recovery.recover import METHODS, recover, weigh
from shelfsense_pipeline.recovery.scaling import scale_up
from shelfsense_pipeline.recovery.settings import (
    RECOVERY_SETTINGS,
    RecoverySettings,
    load_recovery_settings,
)
from shelfsense_pipeline.schema import HOURS_PER_DAY


def find_cutoff(day: int) -> date:
    """The date of a training day. Day 1 is the first one."""
    period = load_settings(SETTINGS).validation.periods["train"]
    cutoff = period.first_day + timedelta(days=day - 1)
    if not period.first_day <= cutoff <= period.last_day:
        raise ValueError(f"the cutoff must be a training day, and day {day} is not")
    return cutoff


def print_bases(recovered: pl.DataFrame) -> None:
    counts = recovered["basis"].value_counts(sort=True)
    for basis, count in counts.iter_rows():
        print(f"    {basis}: {count:,} ({count / recovered.height:.3%})")


def run_recover(
    rows: pl.LazyFrame, options: argparse.Namespace, settings: RecoverySettings
) -> None:
    if options.out and options.out.suffix != ".parquet":
        # Git ignores Parquet files, so recovered data cannot be committed by accident.
        raise ValueError("--out must end in .parquet")
    recovered = recover(rows, find_cutoff(options.cutoff), options.method, settings)
    changed = recovered.select((pl.col("recovered") > pl.col("actual_sales")).mean()).item()
    means = recovered.select(pl.col("actual_sales", "recovered").mean()).row(0)
    print(f"Method {options.method}, days 1 to {options.cutoff}: {recovered.height:,} rows")
    print(f"  exposure of the hour before a stockout: {settings.exposure_of(options.method)}")
    print(f"  rows changed: {changed:.2%}")
    print(f"  average daily sales: {means[0]:.4f}")
    print(f"  average recovered demand: {means[1]:.4f}")
    print("  where the recovered value came from:")
    print_bases(recovered)
    if options.out:
        recovered.write_parquet(options.out)
        print(f"  wrote {options.out}")


def run_pattern(
    rows: pl.LazyFrame, options: argparse.Namespace, settings: RecoverySettings
) -> None:
    """The usual share of a day in each hour, for the categories with the most rows."""
    history = read_history(rows, find_cutoff(options.cutoff))
    groups = make_groups(history, settings.store_clusters)
    pattern = learn_pattern(history, groups, settings)
    by_rows = history.days[CATEGORY].value_counts(sort=True)[CATEGORY].head(options.categories)
    lines = [int(np.searchsorted(groups.categories, category)) for category in by_rows]
    print(f"Share of a day's demand by hour, from fully in-stock days 1 to {options.cutoff}")
    print("hour" + "".join(f"  category {category:<14}" for category in by_rows))
    print("    " + "".join(f"  {kind:>11}" for _ in lines for kind in DAY_TYPES))
    for hour in range(HOURS_PER_DAY):
        shares = pattern.by_day_type[lines, :, hour].ravel()
        print(f"{hour:>4}" + "".join(f"  {share:>11.2%}" for share in shares))
    days = pattern.days[lines].sum(axis=2).ravel()
    print("days" + "".join(f"  {count:>11,}" for count in days))


def run_nights(rows: pl.LazyFrame, options: argparse.Namespace, settings: RecoverySettings) -> None:
    """How much R1 changes when some night hours are always treated as observed. Only a report."""
    history = read_history(rows, find_cutoff(options.cutoff))
    trusting = replace(settings, always_observed_hours=settings.night_report_hours)
    tables = []
    for one in (settings, trusting):
        evidence = weigh(history, one, one.exposure_of("r1"))
        tables.append(to_table(evidence, scale_up(evidence, one)))
    both = pl.DataFrame(
        {name: table["recovered"] for name, table in zip("AB", tables, strict=True)}
    )
    difference, least = (pl.col("B") - pl.col("A")).abs(), settings.night_report_difference
    mean_a, mean_b, moved, average = both.select(
        pl.mean("A"), pl.mean("B"), moved=(difference > least).mean(), average=difference.mean()
    ).row(0)
    hours = ", ".join(map(str, settings.night_report_hours))
    print(f"R1 on days 1 to {options.cutoff}, {both.height:,} rows")
    print(f"  A: every flag is trusted. B: hours {hours} always count as observed.")
    print(f"  average recovered demand: A {mean_a:.4f}, B {mean_b:.4f}")
    print(f"  rows that differ by more than {least}: {moved:.2%}")
    print(f"  average absolute difference: {average:.4f}")
    for name, table in zip("AB", tables, strict=True):
        print(f"  {name}, where the recovered value came from:")
        print_bases(table)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.recovery",
        description="Recover the demand that stockouts hid. It never opens the test week.",
    )
    commands = {"recover": run_recover, "pattern": run_pattern, "nights": run_nights}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--cutoff", type=int, required=True, help="last day to use, from 1")
    parser.add_argument("--method", choices=METHODS, default="r1", help="for `recover`")
    parser.add_argument("--out", type=Path, help="for `recover`: save the table as Parquet")
    parser.add_argument("--categories", type=int, default=3, help="for `pattern`: how many")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--config", type=Path, default=RECOVERY_SETTINGS)
    options = parser.parse_args(arguments)

    started = perf_counter()
    try:
        settings = load_recovery_settings(options.config)
        rows = open_split("train", load_manifest(options.manifest), options.raw)
        commands[options.command](rows, options, settings)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1
    # Linux counts the peak in units of 1024 bytes.
    peak = getrusage(RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    print(f"Took {perf_counter() - started:.1f} seconds, with a peak of {peak:.2f} GB of memory")
    return 0


if __name__ == "__main__":
    sys.exit(main())
