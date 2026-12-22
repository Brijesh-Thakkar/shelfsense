"""The hidden copies of the data, one per protocol. Decision 0012 says what each is for.

A copy has two parts that never mix: the raw rows that methods receive, and the truth that the judge
keeps. The rows are written to files, because holding them all in memory would take too much.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import SERIES
from shelfsense_pipeline.judge.days import Days, read_days, show
from shelfsense_pipeline.judge.pretend_stock import draw_by_day, pretend_stock
from shelfsense_pipeline.judge.random_hours import random_hours
from shelfsense_pipeline.judge.run_out import Hiding, run_out
from shelfsense_pipeline.judge.settings import JudgeSettings
from shelfsense_pipeline.recovery.groups import CATEGORY
from shelfsense_pipeline.recovery.history import TOTAL_SALES, Bools

REALISTIC: Final = "realistic"
RANDOM: Final = "random"
FULL_DAYS: Final = "full-day"


@dataclass(frozen=True, slots=True)
class Copy:
    """`truth` has one line for each day from 6 to 21 in stock that could have been hidden.

    `can_hide` is false when the day could not get a pretend stock. `touched` means that sales or
    flags changed, and `hidden_hours` counts the hours that the judge flagged.
    """

    rows: pl.LazyFrame
    truth: pl.DataFrame


@dataclass(frozen=True, slots=True)
class Task:
    """The true raw rows, the days to score, and a folder for the hidden rows."""

    rows: pl.LazyFrame
    day_one: date
    first: date
    last: date
    folder: Path
    settings: JudgeSettings


def keep_truth(days: Days, hiding: Hiding, can_hide: Bools) -> pl.DataFrame:
    new_flags = hiding.gone & ~days.flagged
    return days.rows.select(
        pl.col(SERIES).cast(pl.Int32),
        pl.col("dt").str.to_date(),
        CATEGORY,
        truth=TOTAL_SALES,
        zero_discount=pl.col("discount") == 0,
        never_flagged=pl.Series(days.never_flagged),
        can_hide=pl.Series(can_hide),
        touched=pl.Series(new_flags.any(axis=1) | (hiding.sales != days.sales).any(axis=1)),
        hidden_hours=pl.Series(new_flags.sum(axis=1)),
    ).filter(pl.Series(days.in_stock))


def save_rows(days: Days, hiding: Hiding, path: Path) -> pl.LazyFrame:
    show(days, hiding).write_parquet(path)
    return pl.scan_parquet(path, glob=False, hive_partitioning=False)


def rows_before(task: Task, first_hidden: date) -> pl.LazyFrame:
    return task.rows.filter(pl.col("dt") < first_hidden.isoformat())


def realistic(task: Task) -> Copy:
    """Sell a pretend stock until it is gone, so that busy days run out more."""
    days = read_days(task.rows, task.first, task.last)
    stock = pretend_stock(task.rows, days, task.settings.pretend_stock)
    can_hide = np.isfinite(stock)
    hiding = run_out(days.sales, np.where(days.in_stock & can_hide, stock, np.inf))
    shown = save_rows(days, hiding, task.folder / f"{REALISTIC}.parquet")
    return Copy(
        pl.concat([rows_before(task, task.first), shown]), keep_truth(days, hiding, can_hide)
    )


def whole_days(task: Task) -> Copy:
    """Hide all 24 hours of some days, chosen at random."""
    days, settings = read_days(task.rows, task.first, task.last), task.settings.full_days
    chance = draw_by_day(days.rows, settings.seed, lambda rng, size: rng.random(size))
    hiding = run_out(days.sales, np.where(days.in_stock & (chance < settings.share), 0, np.inf))
    shown = save_rows(days, hiding, task.folder / f"{FULL_DAYS}.parquet")
    everywhere = np.ones(len(chance), dtype=np.bool_)
    return Copy(
        pl.concat([rows_before(task, task.first), shown]), keep_truth(days, hiding, everywhere)
    )


def hide_window(task: Task, window: int, start: date, end: date) -> Copy:
    """One window of random hiding. Its arrays are freed before the next window is read."""
    settings = task.settings.random_hours
    days = read_days(task.rows, start, end)
    by_day = days.flagged.reshape(days.rows["dt"].n_unique(), -1, days.flagged.shape[1])
    rng = np.random.default_rng([settings.seed, window])
    gone = random_hours(by_day, settings, rng).reshape(days.flagged.shape)
    hiding = Hiding(np.where(gone, 0, days.sales), gone)
    everywhere = np.ones(len(gone), dtype=np.bool_)
    shown = save_rows(days, hiding, task.folder / f"{RANDOM}-{window}.parquet")
    return Copy(shown, keep_truth(days, hiding, everywhere))


def at_random(task: Task) -> Copy:
    """Hide hours without looking at sales, from day 1 on, as the official code does."""
    length = timedelta(days=task.settings.random_hours.window_days)
    parts: list[Copy] = []
    start = task.day_one
    while start <= task.last:
        end = min(start + length - timedelta(days=1), task.last)
        parts.append(hide_window(task, len(parts), start, end))
        start += length
    truth = pl.concat([part.truth for part in parts]).filter(pl.col("dt") >= task.first)
    return Copy(pl.concat([part.rows for part in parts]), truth)


PROTOCOLS: Final[Mapping[str, Callable[[Task], Copy]]] = {
    REALISTIC: realistic,
    RANDOM: at_random,
    FULL_DAYS: whole_days,
}
