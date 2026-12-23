"""Command line: python -m shelfsense_pipeline.judge fit|choose|choose-r3|recovery"""

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.features.panel import SERIES
from shelfsense_pipeline.gates.evidence import find_commit, uncommitted
from shelfsense_pipeline.gates.settings import GATE_SETTINGS, load_gate_settings
from shelfsense_pipeline.judge.base_level import base_levels
from shelfsense_pipeline.judge.bootstrap import STORE, StoreBootstrap
from shelfsense_pipeline.judge.choices_report import (
    ChoicesPage,
    HourlyChoicesPage,
    make_choices,
    render_choices,
    render_hourly_choices,
    score_options,
)
from shelfsense_pipeline.judge.choose import try_hourly, try_options
from shelfsense_pipeline.judge.compare import compare_run_outs, run_out_table
from shelfsense_pipeline.judge.copies import PROTOCOLS, REALISTIC, Task
from shelfsense_pipeline.judge.days import read_days
from shelfsense_pipeline.judge.fit import Expected, fit_factor
from shelfsense_pipeline.judge.pretend_stock import pretend_stock
from shelfsense_pipeline.judge.report import Page, render
from shelfsense_pipeline.judge.results import Plan, judge, series_tiers
from shelfsense_pipeline.judge.settings import JUDGE_SETTINGS, load_judge_settings
from shelfsense_pipeline.profile.settings import PROFILE_SETTINGS, load_profile_settings
from shelfsense_pipeline.profile.tiers import TIER_CUTS, load_cuts
from shelfsense_pipeline.recovery.__main__ import find_cutoff
from shelfsense_pipeline.recovery.settings import RECOVERY_SETTINGS, load_recovery_settings

TUNING: Final = "tuning"
JUDGING: Final = "judging"
REPORTS: Final = {
    TUNING: Path("docs/recovery-results.md"),
    JUDGING: Path("docs/recovery-results-judging.md"),
}
CHOICES: Final = Path("docs/recovery-choices.md")
HOURLY_CHOICES: Final = Path("docs/recovery-choices-r3.md")
JUDGING_LOG: Final = Path("docs/judging-log.md")
# Git ignores this folder. The hidden rows are deleted after the run.
WORK_FOLDER: Final = Path(".cache/judge")
LOG_HEADER: Final = """\
# Every look at the judging days

Days 63 to 90 are for judging recovery, not for choosing. `make judge-recovery DAYS=judging` adds a
line here before it runs. Never remove one.

| Date (UTC) | Commit | Reason |
| --- | --- | --- |
"""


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


def run_choose(options: argparse.Namespace) -> int:
    """Try every choice on the tuning days: of R3, or of R1 and R2. It cannot reach later days."""
    hourly = options.command == "choose-r3"
    if changed := uncommitted():
        raise ValueError(f"commit first, so that the scores belong to one commit: {changed}")
    settings, recovery = (
        load_judge_settings(options.config),
        load_recovery_settings(RECOVERY_SETTINGS),
    )
    gates, commit = load_gate_settings(GATE_SETTINGS), find_commit()
    span, cutoffs = recovery.tuning_days, settings.cutoffs[TUNING]
    first, last = find_cutoff(span.first), find_cutoff(span.last)
    rows = open_split("train", load_manifest(options.manifest), options.raw)
    rows = rows.filter(pl.col("dt") <= last.isoformat())
    tier_of = series_tiers(
        rows,
        find_cutoff(1),
        load_cuts(TIER_CUTS),
        load_profile_settings(PROFILE_SETTINGS).tier_level_decimals,
    )
    options.work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=options.work) as folder:
        copy = PROTOCOLS[REALISTIC](Task(rows, find_cutoff(1), first, last, Path(folder), settings))
        truth = copy.truth.join(tier_of, on=SERIES, how="left", maintain_order="left")
        dates = [*map(find_cutoff, cutoffs)]
        bootstrap = StoreBootstrap.draw(truth[STORE], gates.bootstrap, gates.g2.confidence)
        if hourly:
            scored, values = score_options(try_hourly(copy.rows, dates, recovery), truth)
            page = render_hourly_choices(
                HourlyChoicesPage(
                    scored=scored,
                    values=values,
                    tolerance=recovery.choice_tolerance,
                    span=span,
                    cutoffs=cutoffs,
                    commit=commit,
                    bootstrap=bootstrap,
                    hours_hidden_groups=settings.hours_hidden_groups,
                )
            )
        else:
            tried = try_options(copy.rows, dates, recovery)
            page = render_choices(
                ChoicesPage(
                    choices=make_choices(tried, truth, recovery.choice_tolerance),
                    span=span,
                    cutoffs=cutoffs,
                    commit=commit,
                    bootstrap=bootstrap,
                    hours_hidden_groups=settings.hours_hidden_groups,
                    training_series=recovery.r2.expected.training_series,
                )
            )
    out = options.out or (HOURLY_CHOICES if hourly else CHOICES)
    out.write_text(page, encoding="utf-8")
    print(page)
    print(f"Wrote {out}")
    return 0


def record_judging(log: Path, commit: str, reason: str) -> None:
    """Add one line to the log. It is written before the run, so no run can go missing."""
    if not log.exists():
        log.write_text(LOG_HEADER, encoding="utf-8")
    today = datetime.now(UTC).date().isoformat()
    with log.open("a", encoding="utf-8") as file:
        file.write(f"| {today} | `{commit}` | {' '.join(reason.replace('|', '/').split())} |\n")


def run_recovery(options: argparse.Namespace) -> int:
    """Score every method on the tuning days, or on the judging days when that is confirmed."""
    judging = options.days == JUDGING
    if judging and options.confirm != "yes":
        raise ValueError(
            "the judging days are for judging only. Every look at them makes the result weaker. "
            'To do it anyway, add CONFIRM=yes REASON="why"'
        )
    if judging and not options.reason.strip():
        raise ValueError('a judging run needs a reason for the log: add REASON="why"')
    if changed := uncommitted():
        raise ValueError(f"commit first, so that the scores belong to one commit: {changed}")

    settings, recovery = (
        load_judge_settings(options.config),
        load_recovery_settings(RECOVERY_SETTINGS),
    )
    gates, manifest = load_gate_settings(GATE_SETTINGS), load_manifest(options.manifest)
    commit = find_commit()
    span = recovery.judging_days if judging else recovery.tuning_days
    plan = Plan(find_cutoff(1), span, settings.cutoffs[options.days])
    rows = open_split("train", manifest, options.raw)
    if judging:
        record_judging(options.log, commit, options.reason)
    options.work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=options.work) as folder:
        results = judge(
            rows,
            plan,
            Path(folder),
            settings,
            recovery,
            load_cuts(TIER_CUTS),
            load_profile_settings(PROFILE_SETTINGS).tier_level_decimals,
        )
    stores = results.truth[REALISTIC][STORE]
    page = render(
        Page(
            results=results,
            plan=plan,
            label=options.days,
            commit=commit,
            revision=manifest.revision,
            gates=gates,
            settings=settings,
            recovery=recovery,
            bootstrap=StoreBootstrap.draw(stores, gates.bootstrap, gates.g2.confidence),
        )
    )
    out = options.out or REPORTS[options.days]
    out.write_text(page, encoding="utf-8")
    print(page.partition("## Details")[0])
    print(f"Wrote {out}")
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.judge",
        description="Judge demand recovery on days whose truth is known.",
    )
    commands = {
        "fit": run_fit,
        "choose": run_choose,
        "choose-r3": run_choose,
        "recovery": run_recovery,
    }
    parser.add_argument("command", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--config", type=Path, default=JUDGE_SETTINGS)
    parser.add_argument("--days", choices=REPORTS, default=TUNING, help="for `recovery`")
    parser.add_argument("--confirm", default="", help="`yes` to use the judging days")
    parser.add_argument("--reason", default="", help="why the judging days are used, for the log")
    parser.add_argument("--log", type=Path, default=JUDGING_LOG)
    parser.add_argument("--out", type=Path, help="the report to write")
    parser.add_argument("--work", type=Path, default=WORK_FOLDER, help="for the hidden rows")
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
