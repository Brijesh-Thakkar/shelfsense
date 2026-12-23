"""Run every method on every hidden copy, and collect what the report needs."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from shelfsense_pipeline.features.panel import SERIES
from shelfsense_pipeline.judge.busy import (
    busy_days,
    recorded_sales_by_stock,
    true_sales_by_outcome,
)
from shelfsense_pipeline.judge.compare import compare_run_outs
from shelfsense_pipeline.judge.copies import PROTOCOLS, REALISTIC, Task
from shelfsense_pipeline.judge.days import read_days
from shelfsense_pipeline.judge.fit import RunOuts
from shelfsense_pipeline.judge.pretend_stock import pretend_stock
from shelfsense_pipeline.judge.settings import JudgeSettings
from shelfsense_pipeline.judge.weekly import recover_weekly, score_days
from shelfsense_pipeline.profile.settings import DaySpan
from shelfsense_pipeline.profile.tiers import TierCuts, series_levels, tier
from shelfsense_pipeline.recovery.recover import METHODS
from shelfsense_pipeline.recovery.settings import RecoverySettings


@dataclass(frozen=True, slots=True)
class Plan:
    """What to judge. `cutoffs` are day numbers, like the `span`."""

    day_one: date
    span: DaySpan
    cutoffs: Sequence[int]

    def __post_init__(self) -> None:
        ordered = list(self.cutoffs) == sorted(set(self.cutoffs))
        if not ordered or self.cutoffs[0] < self.span.first or self.cutoffs[-1] != self.span.last:
            raise ValueError("the cutoffs must rise within the days, and end on the last day")

    def date_of(self, day: int) -> date:
        return self.day_one + timedelta(days=day - 1)


@dataclass(frozen=True, slots=True)
class Results:
    """`truth` and `scored` are by protocol, and `scored` then by method.

    They hold all days in stock from 6 to 21. `never_flagged` marks the days of the headline.
    """

    real: RunOuts
    pretend: RunOuts
    by_stock: pl.DataFrame
    by_outcome: pl.DataFrame
    by_busy: pl.DataFrame
    truth: Mapping[str, pl.DataFrame]
    scored: Mapping[str, Mapping[str, pl.DataFrame]]


def series_tiers(rows: pl.LazyFrame, day_one: date, tiers: TierCuts, decimals: int) -> pl.DataFrame:
    """The frozen demand tier of each series, for the tables of the reports."""
    days = [
        (day_one + timedelta(days=day - 1)).isoformat()
        for day in range(tiers.first_day, tiers.last_day + 1)
    ]
    return series_levels(rows, days, decimals).select(
        pl.col(SERIES).cast(pl.Int32), tier=tier(tiers)
    )


def judge(
    rows: pl.LazyFrame,
    plan: Plan,
    folder: Path,
    settings: JudgeSettings,
    recovery: RecoverySettings,
    tiers: TierCuts,
    tier_decimals: int,
) -> Results:
    """`folder` takes the hidden rows. Nothing after the last day of the plan is ever read."""
    first, last = plan.date_of(plan.span.first), plan.date_of(plan.span.last)
    rows = rows.filter(pl.col("dt") <= last.isoformat())
    task = Task(rows, plan.day_one, first, last, folder, settings)

    tier_of = series_tiers(rows, plan.day_one, tiers, tier_decimals)
    truth, scored = {}, {}
    for name, protocol in PROTOCOLS.items():
        copy = protocol(task)
        truth[name] = copy.truth.join(tier_of, on=SERIES, how="left", maintain_order="left")
        scored[name] = {
            method: score_days(
                truth[name],
                recover_weekly(copy.rows, [*map(plan.date_of, plan.cutoffs)], method, recovery),
            )
            for method in METHODS
        }

    days = read_days(rows, first, last)
    real, pretend = compare_run_outs(days, pretend_stock(rows, days, settings.pretend_stock))
    judged = truth[REALISTIC].filter("never_flagged", "can_hide")
    return Results(
        real=real,
        pretend=pretend,
        by_stock=recorded_sales_by_stock(days),
        by_outcome=true_sales_by_outcome(judged),
        by_busy=busy_days(judged),
        truth=truth,
        scored=scored,
    )
