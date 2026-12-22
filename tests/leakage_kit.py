"""Catch code that uses the future (TEST-2). It works for anything made from the data on `as_of`.

A subject is a function of the raw tables and a list of requests. It returns the same rows in the
same order on every call. If its output depends on the horizon, it must have a `horizon` column.
Features plug in now. Recovered demand (M2) and forecasts (M3) can plug in the same way.

The kit changes only what nobody can know on `as_of`, runs the subject again, and reports every
output column that moved. An empty list means that no leak was found.
"""

from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Final

import numpy as np
import polars as pl
from shelfsense_pipeline.features.panel import KEY, RAW_PLAN_COLUMNS, SERIES

WEATHER: Final = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")
MAX_HORIZON: Final = 7
# The date of each row.
row_day = pl.col("dt").str.to_date()

SCRAMBLED: Final = "everything after as_of scrambled, except the plan"
DELETED: Final = "rows after as_of deleted, plan kept"
WEATHER_SCRAMBLED: Final = "weather after as_of scrambled"
PLAN_ON_TARGET: Final = "plan changed on the target day"
PLAN_AFTER_TARGET: Final = "plan changed after the target day"
ZERO_ON_TARGET: Final = "discount 0 on the target day"


@dataclass(frozen=True, slots=True)
class Tables:
    """Raw rows. The history holds later days too, as the training table does."""

    history: pl.DataFrame
    plan: pl.DataFrame

    @classmethod
    def of(cls, rows: pl.DataFrame) -> Tables:
        return cls(rows, rows.select(*KEY, *RAW_PLAN_COLUMNS))

    def with_plan(self, days: pl.Expr, **values: pl.Expr) -> Tables:
        """Change planned columns on some days, in both tables, so they never disagree."""
        changes = [
            pl.when(days).then(value).otherwise(pl.col(name)).alias(name)
            for name, value in values.items()
        ]
        return Tables(self.history.with_columns(changes), self.plan.with_columns(changes))


type Subject = Callable[[Tables, pl.DataFrame], pl.DataFrame]


@dataclass(frozen=True, slots=True)
class Leak:
    check: str
    as_of: date
    columns: frozenset[str]


def scramble(
    rows: pl.DataFrame, days: pl.Expr, columns: Collection[str], rng: np.random.Generator
) -> pl.DataFrame:
    """Random values, far from the real ones, of the right type."""

    def noise(dtype: pl.DataType) -> pl.Series:
        if isinstance(dtype, pl.List):
            hours = rng.uniform(100, 1000, size=(rows.height, 24))
            return pl.Series(hours).arr.to_list().cast(dtype)
        return pl.Series(rng.uniform(100, 1000, size=rows.height)).cast(dtype)

    return rows.with_columns(
        pl.when(days).then(noise(rows.schema[name])).otherwise(pl.col(name)).alias(name)
        for name in columns
    )


def last_valid_discounts(rows: pl.DataFrame, as_of: date) -> pl.DataFrame:
    """Worked out here from the raw rows, so it does not trust the code under test."""
    valid = rows.filter(row_day <= as_of, pl.col("discount") > 0).sort("dt")
    last = valid.group_by(SERIES).agg(stand_in=pl.col("discount").last().clip(upper_bound=1))
    series = rows.select(SERIES).unique()
    return series.join(last, on=SERIES, how="left").with_columns(pl.col("stand_in").fill_null(1.0))


def moved(before: pl.DataFrame, after: pl.DataFrame, rows: pl.Expr | None = None) -> frozenset[str]:
    """The output columns that differ. A subject without horizons is compared as a whole."""
    if rows is not None and "horizon" in before.columns:
        before, after = before.filter(rows), after.filter(rows)
    if before.columns != after.columns or before.height != after.height:
        return frozenset(before.columns) | frozenset(after.columns)
    return frozenset(name for name in before.columns if not before[name].equals(after[name]))


def check_date(
    subject: Subject,
    tables: Tables,
    as_of: date,
    plan_outputs: Collection[str],
    rng: np.random.Generator,
) -> Iterator[Leak]:
    horizons = pl.DataFrame({"horizon": range(1, MAX_HORIZON + 1)})
    series = tables.history.select(SERIES).unique().sort(SERIES)
    requests = series.with_columns(as_of=pl.lit(as_of)).join(horizons, how="cross")
    later, horizon = row_day > as_of, pl.col("horizon")
    if not tables.history.filter(row_day > as_of + timedelta(days=MAX_HORIZON)).height:
        raise ValueError(f"{as_of} is too late: the last target day needs a later day to change")

    def run(changed: Tables) -> pl.DataFrame:
        if changed.history.equals(tables.history) and changed.plan.equals(tables.plan):
            raise ValueError("the change did nothing, so it cannot show a leak")
        return subject(changed, requests)

    before = subject(tables, requests)
    history = tables.history
    unplanned = [name for name in history.columns if name not in (*KEY, *RAW_PLAN_COLUMNS)]
    hidden = {
        SCRAMBLED: scramble(history, later, unplanned, rng),
        DELETED: history.filter(~later),
        WEATHER_SCRAMBLED: scramble(history, later, WEATHER, rng),
    }
    for check, changed in hidden.items():
        yield Leak(check, as_of, moved(before, run(replace(tables, history=changed))))

    # Day `ahead` is the target day of one horizon, and comes after the target of all shorter ones.
    # The last round changes every day after the longest horizon.
    for ahead in range(1, MAX_HORIZON + 2):
        day = as_of + timedelta(days=ahead)
        after = run(
            tables.with_plan(
                row_day == day if ahead <= MAX_HORIZON else row_day >= day,
                discount=pl.when(pl.col("discount") == 0.35).then(0.65).otherwise(0.35),
                activity_flag=1 - pl.col("activity_flag"),
                holiday_flag=1 - pl.col("holiday_flag"),
            )
        )
        yield Leak(PLAN_AFTER_TARGET, as_of, moved(before, after, horizon < ahead))
        on_target = moved(before, after, horizon == ahead)
        yield Leak(PLAN_ON_TARGET, as_of, on_target - frozenset(plan_outputs))

    stand_in = last_valid_discounts(history, as_of)
    joined = Tables(
        history.join(stand_in, on=SERIES, how="left", maintain_order="left"),
        tables.plan.join(stand_in, on=SERIES, how="left", maintain_order="left"),
    )
    targets = later & (row_day <= as_of + timedelta(days=MAX_HORIZON))
    zero, valid = (
        joined.with_plan(targets, discount=value) for value in (pl.lit(0.0), pl.col("stand_in"))
    )
    outputs = [
        run(Tables(changed.history.drop("stand_in"), changed.plan.drop("stand_in")))
        for changed in (zero, valid)
    ]
    yield Leak(ZERO_ON_TARGET, as_of, moved(outputs[0], outputs[1]))


def find_leaks(
    subject: Subject,
    rows: pl.DataFrame,
    as_of_dates: Sequence[date],
    *,
    plan_outputs: Collection[str] = (),
    seed: int,
) -> list[Leak]:
    """Every check, on every date and all horizons. Only `plan_outputs` may follow the plan."""
    rng = np.random.default_rng(seed)
    tables = Tables.of(rows)
    return [
        leak
        for as_of in as_of_dates
        for leak in check_date(subject, tables, as_of, plan_outputs, rng)
        if leak.columns
    ]
