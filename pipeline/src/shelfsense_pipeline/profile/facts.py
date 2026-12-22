"""One small function per published fact. Each returns one number, and shares go from 0 to 1."""

from collections.abc import Sequence

import polars as pl

from shelfsense_pipeline.dataset.rules import is_missing
from shelfsense_pipeline.dataset.validate import SERIES, count_days
from shelfsense_pipeline.profile.hours import (
    CLOSING_HOUR,
    STOCK_HOURS,
    count_hours,
    is_out,
    measure,
    sale,
)
from shelfsense_pipeline.schema import HOURS_PER_DAY, SALES_SCHEMA


def missing_values(rows: pl.LazyFrame) -> float:
    """Cells that are null, NaN or infinite. An hourly list counts as one cell."""
    return measure(rows, pl.sum_horizontal(is_missing(name).sum() for name in SALES_SCHEMA))


def duplicate_rows(rows: pl.LazyFrame, days: Sequence[str]) -> float:
    """Rows that repeat a store, product and day."""
    return float(count_days(rows, days)["repeated"].sum())


def missing_days(rows: pl.LazyFrame, days: Sequence[str]) -> float:
    """Days without a row, added up over all series."""
    return float(count_days(rows, days)["missing"].sum())


def wrong_daily_totals(rows: pl.LazyFrame, tolerance: float) -> float:
    """Rows whose daily sales differ from the sum of the 24 hourly sales."""
    gap = pl.col("sale_amount") - pl.col("hours_sale").list.sum()
    return measure(rows, (gap.abs() > tolerance).sum())


def hours_out_of_stock(rows: pl.LazyFrame) -> float:
    """Share of all hours 6 to 21 that are flagged."""
    return measure(rows, count_hours(is_out, STOCK_HOURS) / (pl.len() * len(STOCK_HOURS)))


def days_with_a_stockout(rows: pl.LazyFrame) -> float:
    """Share of rows with at least one flagged hour from 6 to 21."""
    return measure(rows, (pl.col("stock_hour6_22_cnt") > 0).mean())


def days_out_all_day(rows: pl.LazyFrame) -> float:
    """Share of rows with all 16 hours from 6 to 21 flagged."""
    return measure(rows, (pl.col("stock_hour6_22_cnt") == len(STOCK_HOURS)).mean())


def partly_out_days_out_at_closing(rows: pl.LazyFrame) -> float:
    """Of the rows with 1 to 15 flagged hours, the share with hour 21 flagged."""
    partly = pl.col("stock_hour6_22_cnt").is_between(1, len(STOCK_HOURS) - 1)
    return measure(rows, is_out(CLOSING_HOUR).filter(partly).mean())


def flagged_hours_with_a_sale(rows: pl.LazyFrame) -> float:
    """Of the flagged hours from 6 to 21, the share with sales above 0."""
    sold = count_hours(lambda hour: is_out(hour) & (sale(hour) > 0), STOCK_HOURS)
    return measure(rows, sold / count_hours(is_out, STOCK_HOURS))


def unflagged_hours_with_a_sale(rows: pl.LazyFrame) -> float:
    """Of the hours from 6 to 21 without a flag, the share with sales above 0."""
    sold = count_hours(lambda hour: ~is_out(hour) & (sale(hour) > 0), STOCK_HOURS)
    return measure(rows, sold / count_hours(lambda hour: ~is_out(hour), STOCK_HOURS))


def products_per_store(rows: pl.LazyFrame) -> pl.DataFrame:
    """The number of different products in each store."""
    products = pl.col("product_id").n_unique().alias("products")
    return rows.group_by("store_id").agg(products).collect(engine="streaming")


def products_per_store_mean(rows: pl.LazyFrame) -> float:
    return measure(products_per_store(rows).lazy(), pl.col("products").mean())


def products_per_store_min(rows: pl.LazyFrame) -> float:
    return measure(products_per_store(rows).lazy(), pl.col("products").min())


def products_per_store_max(rows: pl.LazyFrame) -> float:
    return measure(products_per_store(rows).lazy(), pl.col("products").max())


def is_multiple(amount: pl.Expr, step: float, tolerance: float) -> pl.Expr:
    """A whole number of steps, allowing only for float rounding."""
    steps = amount / step
    return (steps - steps.round()).abs() <= tolerance / step


def daily_sales_in_steps(rows: pl.LazyFrame, step: float, tolerance: float) -> float:
    """Of the daily sales above 0, the share that is a multiple of the step."""
    amount = pl.col("sale_amount")
    return measure(rows, is_multiple(amount, step, tolerance).filter(amount > 0).mean())


def daily_sales_with_zeros_in_steps(rows: pl.LazyFrame, step: float, tolerance: float) -> float:
    """Of all daily sales, the share that is a multiple of the step. Zero is a multiple."""
    return measure(rows, is_multiple(pl.col("sale_amount"), step, tolerance).mean())


def hourly_sales_in_steps(rows: pl.LazyFrame, step: float, tolerance: float) -> float:
    """Of the hourly sales above 0, at any hour, the share that is a multiple of the step."""
    hours = range(HOURS_PER_DAY)
    whole = count_hours(
        lambda hour: (sale(hour) > 0) & is_multiple(sale(hour), step, tolerance), hours
    )
    return measure(rows, whole / count_hours(lambda hour: sale(hour) > 0, hours))


def in_stock_weeks(rows: pl.LazyFrame, week: Sequence[str]) -> float:
    """Share of series with no flagged hour from 6 to 21 on any day of the week."""
    never_out = (pl.col("stock_hour6_22_cnt") == 0).all().alias("never_out")
    weeks = rows.filter(pl.col("dt").is_in(week)).group_by(SERIES).agg(never_out)
    return measure(weeks, pl.col("never_out").mean())


def average_daily_sales(rows: pl.LazyFrame, week: Sequence[str]) -> float:
    """Mean sales of one series on one day, over the days of the week."""
    return measure(rows, pl.col("sale_amount").filter(pl.col("dt").is_in(week)).mean())


def non_working_days(rows: pl.LazyFrame) -> float:
    """Share of rows with holiday_flag 1, which marks weekends as well as holidays."""
    return measure(rows, (pl.col("holiday_flag") == 1).mean())


def zero_discounts(rows: pl.LazyFrame) -> float:
    """Share of rows with a discount of exactly 0, which is not a possible price."""
    return measure(rows, (pl.col("discount") == 0).mean())


def discounts_above_one(rows: pl.LazyFrame) -> float:
    """Number of rows with a discount above 1, which would be a price increase."""
    return measure(rows, (pl.col("discount") > 1).sum())
