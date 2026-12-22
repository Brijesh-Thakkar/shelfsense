"""Expressions for one hour of the day, taken from the hourly lists.

Reading hour by hour keeps one row per day. Exploding the lists would make 108 million rows.
"""

from collections.abc import Callable, Iterable
from typing import Final

import polars as pl

from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY, OUT_OF_STOCK

# The hours used for every stock measure: 6 to 21.
STOCK_HOURS: Final = range(*COUNTED_HOURS.indices(HOURS_PER_DAY))
CLOSING_HOUR: Final = STOCK_HOURS[-1]


def is_out(hour: int | pl.Expr) -> pl.Expr:
    return pl.col("hours_stock_status").list.get(hour) == OUT_OF_STOCK


def sale(hour: int | pl.Expr) -> pl.Expr:
    return pl.col("hours_sale").list.get(hour)


def count_hours(condition: Callable[[int], pl.Expr], hours: Iterable[int]) -> pl.Expr:
    """How many hours of all rows meet the condition."""
    return pl.sum_horizontal(condition(hour).sum().cast(pl.Int64) for hour in hours)


def measure(rows: pl.LazyFrame, value: pl.Expr) -> float:
    """One number from all rows, without loading them all."""
    return float(rows.select(value).collect(engine="streaming").item())
