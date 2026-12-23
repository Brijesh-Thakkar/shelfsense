"""The cleaned tables as arrays with one line per series and one column per day.

Only `build.py` and `view.py` may touch a panel. Feature functions receive a `View` instead.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Final

import polars as pl
from numpy.typing import NDArray

from shelfsense_pipeline.features.clean import clean

type Array = NDArray[Any]

SERIES: Final = ("store_id", "product_id")
KEY: Final = (*SERIES, "dt")
# Everything the plan may hold, after cleaning.
PLAN_COLUMNS: Final = ("discount", "activity_flag", "non_working_day")
# The same columns with their names in the files.
RAW_PLAN_COLUMNS: Final = ("discount", "activity_flag", "holiday_flag")


@dataclass(frozen=True, slots=True)
class Grid:
    """Arrays of shape (series, days). Hourly columns have a third axis for the hours."""

    first_day: date
    days: int
    series: pl.DataFrame
    values: Mapping[str, Array]

    def position(self, day: date) -> int:
        return (day - self.first_day).days


@dataclass(frozen=True, slots=True)
class Panel:
    history: Grid
    plan: Grid


def compact(name: str, dtype: pl.DataType) -> pl.Expr:
    """32 bits are enough for every column. An integer that does not fit is an error."""
    if isinstance(dtype, pl.List):
        return pl.col(name).cast(pl.List(pl.Float32 if dtype.inner.is_float() else pl.Int32))
    if dtype.is_float():
        return pl.col(name).cast(pl.Float32)
    return pl.col(name).cast(pl.Int32) if dtype.is_integer() else pl.col(name)


def to_array(column: pl.Series, series: int, days: int) -> Array:
    """A missing discount becomes NaN. Nothing else may be missing."""
    if column.null_count() and column.name != "discount":
        raise ValueError(f"{column.name} has {column.null_count()} missing values")
    if not isinstance(column.dtype, pl.List):
        return column.to_numpy().reshape(series, days)
    hours = column.explode(empty_as_null=True).to_numpy()
    return hours.reshape(series, days, hours.size // len(column))


def make_grid(rows: pl.LazyFrame) -> Grid:
    """Rows as they are in the files, where a day is written as text."""
    return fill_grid(rows.with_columns(pl.col("dt").str.to_date()))


def fill_grid(rows: pl.LazyFrame) -> Grid:
    """Every series needs every day exactly once, as `make validate-data` checks on the files."""
    schema = rows.collect_schema()
    table = rows.select(compact(name, dtype) for name, dtype in schema.items()).sort(KEY).collect()
    if table.is_empty():
        raise ValueError("there are no rows")
    first, last = table.select(first=pl.min("dt"), last=pl.max("dt")).row(0)
    days = (last - first).days + 1
    series = table.select(SERIES).unique(maintain_order=True)
    calendar = pl.Series([first + timedelta(days=day) for day in range(days)])
    if (
        table.height != series.height * days
        or not (table["dt"].to_numpy().reshape(series.height, days) == calendar.to_numpy()).all()
    ):
        raise ValueError("every series must have every day exactly once")
    values = {
        name: to_array(table[name], series.height, days) for name in table.columns if name != "dt"
    }
    return Grid(first, days, series, values)


def make_panel(history: pl.LazyFrame, plan: pl.LazyFrame) -> Panel:
    """Both tables hold raw rows. Cleaning happens here, so no caller can forget it.

    For training, the plan is the same table as the history. For a live forecast it is a short table
    of the days ahead. Of the plan, only the key and the three planned columns are kept.
    """
    planned = plan.select(*KEY, *RAW_PLAN_COLUMNS)
    panel = Panel(
        history=make_grid(clean(history)),
        plan=make_grid(clean(planned).select(*KEY, *PLAN_COLUMNS)),
    )
    if not panel.history.series.equals(panel.plan.series):
        raise ValueError("the history and the plan must hold the same series")
    return panel


def panel_of_known_days(days: pl.LazyFrame) -> Panel:
    """A panel from days that are already cut and cleaned, and that have a `dt` of type date.

    The plan holds the same days, so the last target day is the last known day.
    """
    return Panel(fill_grid(days), fill_grid(days.select(*KEY, *PLAN_COLUMNS)))
