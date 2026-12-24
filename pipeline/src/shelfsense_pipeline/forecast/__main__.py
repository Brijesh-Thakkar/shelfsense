"""Command line: python -m shelfsense_pipeline.forecast --days tuning|judging"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.forecast.metrics import forecast_metrics
from shelfsense_pipeline.forecast.origin import code_of
from shelfsense_pipeline.forecast.pieces import Pieces
from shelfsense_pipeline.forecast.report import Page, render
from shelfsense_pipeline.forecast.results import score_forecasts
from shelfsense_pipeline.forecast.run import M1, MAKER, Run, Settings
from shelfsense_pipeline.forecast.settings import (
    FORECAST_SETTINGS,
    JUDGING,
    TUNING,
    load_forecast_settings,
)
from shelfsense_pipeline.gates.evidence import find_commit, uncommitted
from shelfsense_pipeline.gates.settings import GATE_SETTINGS, load_gate_settings
from shelfsense_pipeline.judge.bootstrap import STORE, StoreBootstrap
from shelfsense_pipeline.judge.run import record_judging
from shelfsense_pipeline.recovery.__main__ import find_cutoff
from shelfsense_pipeline.recovery.settings import RECOVERY_SETTINGS, load_recovery_settings

REPORTS: Final = {
    TUNING: Path("docs/forecast-results.md"),
    JUDGING: Path("docs/forecast-results-judging.md"),
}
JUDGING_LOG: Final = Path("docs/judging-log.md")
# Git ignores this folder.
WORK_FOLDER: Final = Path(".cache/forecast")


def refuse_judging(options: argparse.Namespace, *, frozen: bool) -> None:
    """The judging days open only on purpose, with a reason, and after every choice is frozen."""
    if options.confirm != "yes":
        raise ValueError(
            "the judging days are for judging only. Every look at them makes the result weaker. "
            'To do it anyway, add --confirm yes --reason "why"'
        )
    if not options.reason.strip():
        raise ValueError('a judging run needs a reason for the log: add --reason "why"')
    if not frozen:
        raise ValueError(f"nothing is frozen yet: fill in `chosen` in {FORECAST_SETTINGS} first")


def score_all(options: argparse.Namespace) -> None:
    settings = Settings(
        load_forecast_settings(FORECAST_SETTINGS), load_recovery_settings(RECOVERY_SETTINGS)
    )
    forecast, judging = settings.forecast, options.days == JUDGING
    frozen = forecast.chosen if judging else None
    if judging:
        refuse_judging(options, frozen=frozen is not None)
    if changed := uncommitted():
        raise ValueError(f"commit first, so that the scores belong to one commit: {changed}")
    gates, manifest, commit = (
        load_gate_settings(GATE_SETTINGS),
        load_manifest(options.manifest),
        find_commit(),
    )
    # Nothing after the last forecast day is ever read.
    last = find_cutoff(forecast.days_of(options.days).last)
    rows = open_split("train", manifest, options.raw).filter(pl.col("dt") <= last.isoformat())
    if judging:
        record_judging(options.log, commit, f"Forecast: {options.reason}")

    cutoffs = forecast.cutoffs[options.days]
    pieces = Pieces.of(
        options.work, code_of(MAKER), settings.recipe, manifest.files["train"].sha256
    )
    tried = [frozen.option] if frozen else list(forecast.model.options)
    run = Run(rows, find_cutoff(1), tried, settings, pieces, lambda text: print(text, flush=True))
    run.make(cutoffs)
    results = score_forecasts(run, cutoffs, frozen)
    page = Page(
        results=results,
        label=options.days,
        cutoffs=cutoffs,
        commit=commit,
        revision=manifest.revision,
        settings=forecast,
        bootstrap=StoreBootstrap.draw(
            results.scored[M1][STORE],
            gates.bootstrap,
            gates.g2.confidence,
            forecast_metrics(forecast.quantiles, forecast.interval),
        ),
    )
    out = options.out or REPORTS[options.days]
    text = render(page)
    out.write_text(text, encoding="utf-8")
    print(text.partition("## By days ahead")[0])
    print(f"Wrote {out}")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.forecast",
        description="Make and score the forecasts of every model.",
    )
    parser.add_argument("--days", choices=REPORTS, default=TUNING)
    parser.add_argument("--confirm", default="", help="`yes` to use the judging days")
    parser.add_argument("--reason", default="", help="why the judging days are used, for the log")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--log", type=Path, default=JUDGING_LOG)
    parser.add_argument("--out", type=Path, help="the report to write")
    parser.add_argument("--work", type=Path, default=WORK_FOLDER, help="for finished pieces")
    options = parser.parse_args(arguments)

    started = perf_counter()
    try:
        score_all(options)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1
    # Linux counts the peak in units of 1024 bytes.
    peak = getrusage(RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    print(f"Took {perf_counter() - started:.1f} seconds, with a peak of {peak:.2f} GB of memory")
    return 0


if __name__ == "__main__":
    sys.exit(main())
