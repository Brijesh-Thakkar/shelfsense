"""Command line: python -m shelfsense_pipeline.judge fit"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.judge.base_level import base_levels
from shelfsense_pipeline.judge.compare import compare_run_outs, run_out_table
from shelfsense_pipeline.judge.days import read_days
from shelfsense_pipeline.judge.fit import Expected, fit_factor
from shelfsense_pipeline.judge.pretend_stock import pretend_stock
from shelfsense_pipeline.judge.settings import JUDGE_SETTINGS, load_judge_settings
from shelfsense_pipeline.recovery.__main__ import find_cutoff


def run_fit(options: argparse.Namespace) -> int:
    """Find the factor again, and compare real run-outs with those of the frozen factor."""
    settings = load_judge_settings(options.config)
    fit, stock_settings = settings.fit, settings.pretend_stock
    rows = open_split("train", load_manifest(options.manifest), options.raw)
    first, last = find_cutoff(fit.days.first), find_cutoff(fit.days.last)
    days = read_days(rows, first, last)
    real, pretend = compare_run_outs(days, pretend_stock(rows, days, stock_settings))
    base = base_levels(rows, first, last, stock_settings.days_before)["base"].to_numpy()
    judged = days.never_flagged & (base > 0)
    best = fit_factor(Expected(days.sales[judged], base[judged]), real, fit)

    print(f"Days {fit.days.first} to {fit.days.last}, with the frozen factor")
    print(run_out_table(real, pretend))
    print(f"Frozen: {stock_settings.factor}. Best on these days: {best}")
    if real.gap(pretend) > fit.largest_gap:
        print(f"Stopped: a gap is over {fit.largest_gap * 100:g} points", file=sys.stderr)
        return 1
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.judge",
        description="Judge demand recovery on days whose truth is known.",
    )
    commands = {"fit": run_fit}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--config", type=Path, default=JUDGE_SETTINGS)
    options = parser.parse_args(arguments)

    started = perf_counter()
    try:
        code = commands[options.command](options)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1
    # Linux counts the peak in units of 1024 bytes.
    peak = getrusage(RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    print(f"Took {perf_counter() - started:.1f} seconds, with a peak of {peak:.2f} GB of memory")
    return code


if __name__ == "__main__":
    sys.exit(main())
