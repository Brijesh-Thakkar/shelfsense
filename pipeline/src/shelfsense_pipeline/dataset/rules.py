"""Rules that one row can break by itself. Each expression is true for a broken row."""

from collections.abc import Mapping, Sequence
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.settings import ValidationSettings
from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY, OUT_OF_STOCK, SALES_SCHEMA

FLAGS: Final = ("hours_stock_status", "holiday_flag", "activity_flag")


def is_missing(name: str) -> pl.Expr:
    """Null, or for a number also NaN and infinity. In a list, one such value is enough."""
    column, dtype = pl.col(name), SALES_SCHEMA[name]
    missing = column.is_null()
    if isinstance(dtype, pl.List):
        missing |= column.list.drop_nulls().list.len() != column.list.len()
        if dtype.inner == pl.Float64():
            missing |= ~column.list.sum().is_finite()
    elif dtype == pl.Float64():
        missing |= ~column.is_finite()
    return missing


def is_outside(name: str, low: float, high: float) -> pl.Expr:
    """Outside the range, both ends allowed. In a list, one such value is enough."""
    column = pl.col(name)
    if isinstance(SALES_SCHEMA[name], pl.List):
        return (column.list.min() < low) | (column.list.max() > high)
    return (column < low) | (column > high)


def error_rules(settings: ValidationSettings, days: Sequence[str]) -> Mapping[str, pl.Expr]:
    lists = [name for name, dtype in SALES_SCHEMA.items() if isinstance(dtype, pl.List)]
    hourly_sum = pl.col("hours_sale").list.sum()
    counted = pl.col("hours_stock_status").list.slice(
        COUNTED_HOURS.start, COUNTED_HOURS.stop - COUNTED_HOURS.start
    )
    return {
        **{f"missing value in {name}": is_missing(name) for name in SALES_SCHEMA},
        **{
            f"{name} without {HOURS_PER_DAY} values": pl.col(name).list.len() != HOURS_PER_DAY
            for name in lists
        },
        **{f"{name} other than 0 or 1": is_outside(name, 0, 1) for name in FLAGS},
        **{
            f"{name} outside {limits.min} to {limits.max}": is_outside(name, limits.min, limits.max)
            for name, limits in settings.ranges.items()
        },
        "sale_amount different from the sum of hours_sale": (
            (pl.col("sale_amount") - hourly_sum).abs() > settings.sum_tolerance
        ),
        "stock_hour6_22_cnt different from the flags": (
            pl.col("stock_hour6_22_cnt") != counted.list.count_matches(OUT_OF_STOCK)
        ),
        f"dt outside {days[0]} to {days[-1]}": ~pl.col("dt").is_in(days),
    }


# Known and harmless, so they are counted but never stop the work. See PRD section 3, trap 9.
ODDITY_RULES: Final[Mapping[str, pl.Expr]] = {
    "discount equal to 0": pl.col("discount") == 0,
    "discount above 1": pl.col("discount") > 1,
}
