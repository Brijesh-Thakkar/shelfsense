"""A closer look at the rows with discount 0, which is not a possible price. A report only."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.validate import SERIES
from shelfsense_pipeline.schema import COUNTED_HOURS

SALES: Final[pl.Expr] = pl.col("sale_amount")
IS_ZERO: Final[pl.Expr] = pl.col("discount").eq(0)
FLAGGED_HOURS: Final[pl.Expr] = pl.col("stock_hour6_22_cnt")


def zero_extent(rows: pl.LazyFrame) -> dict[str, float]:
    """What the rows with discount 0 touch, and their share of all rows and all sales."""
    found = rows.select(
        rows=IS_ZERO.sum(),
        series=pl.struct(SERIES).filter(IS_ZERO).n_unique(),
        products=pl.col("product_id").filter(IS_ZERO).n_unique(),
        stores=pl.col("store_id").filter(IS_ZERO).n_unique(),
        categories=pl.col("first_category_id").filter(IS_ZERO).n_unique(),
        share_of_rows=IS_ZERO.mean(),
        share_of_sales=SALES.filter(IS_ZERO).sum() / SALES.sum(),
    )
    return found.collect(engine="streaming").row(0, named=True)


def zero_sales_levels(rows: pl.LazyFrame) -> pl.DataFrame:
    """Daily sales on fully in-stock days. The middle two lines hold exactly the same series."""
    in_stock = rows.filter(FLAGGED_HOURS == 0).select(*SERIES, zero=IS_ZERO, sales=SALES)
    zero = pl.col("zero")
    ever_zero = rows.group_by(SERIES).agg(ever_zero=IS_ZERO.any())
    kinds = in_stock.group_by(SERIES).agg(has_both=zero.any() & (~zero).any())
    marked = in_stock.join(ever_zero, on=SERIES).join(kinds, on=SERIES)
    groups = {
        "discount 0, all series": zero,
        "discount 0, series with both kinds of day": zero & pl.col("has_both"),
        "other days of those same series": ~zero & pl.col("has_both"),
        "series that never have discount 0": ~pl.col("ever_zero"),
    }
    return pl.concat(
        [
            marked.filter(member).select(
                days=pl.lit(name),
                rows=pl.len(),
                series=pl.struct(SERIES).n_unique(),
                mean=pl.col("sales").mean(),
                median=pl.col("sales").median(),
                p90=pl.col("sales").quantile(0.9, "linear"),
            )
            for name, member in groups.items()
        ]
    ).collect(engine="streaming")


def zero_sales_ratio(rows: pl.LazyFrame) -> float | None:
    """The median series: its mean on discount-0 days divided by its mean on its other days."""
    ratios = (
        rows.filter(FLAGGED_HOURS == 0)
        .group_by(SERIES)
        .agg(zero=SALES.filter(IS_ZERO).mean(), other=SALES.filter(~IS_ZERO).mean())
        .filter(pl.col("other") > 0)
        .select((pl.col("zero") / pl.col("other")).median())
    )
    median: float | None = ratios.collect(engine="streaming").item()
    return median


def zero_runs(rows: pl.LazyFrame) -> pl.DataFrame:
    """One line per run of consecutive discount-0 days of a series, with its length."""
    day = pl.col("dt").str.to_date()
    # Within a run, the day and the position rise together, so their difference stays the same.
    return (
        rows.filter(IS_ZERO)
        .select(*SERIES, day=day)
        .sort(*SERIES, "day")
        .with_columns(position=pl.int_range(pl.len()).over(SERIES))
        .with_columns(run=pl.col("day").dt.epoch("d") - pl.col("position"))
        .group_by(*SERIES, "run")
        .agg(first=pl.col("day").min(), days=pl.len())
        .sort(*SERIES, "first")
        .drop("run")
        .collect(engine="streaming")
    )


def summarise_runs(runs: pl.DataFrame, period: Sequence[str]) -> dict[str, float]:
    """Runs that touch the first or last day may be longer than we can see."""
    days, start = pl.col("days"), pl.col("first")
    end = start + pl.duration(days=days - 1)
    first, last = date.fromisoformat(period[0]), date.fromisoformat(period[-1])
    return runs.select(
        runs=pl.len(),
        one_day=(days == 1).mean(),
        mean=days.mean(),
        median=days.median(),
        p90=days.quantile(0.9, "linear"),
        longest=days.max(),
        at_an_edge=((start == first) | (end == last)).sum(),
        whole_period=(days == len(period)).sum(),
    ).row(0, named=True)


def zero_spread(rows: pl.LazyFrame) -> pl.DataFrame:
    """One line per product and day with a discount 0: its stores, and the share that show 0."""
    return (
        rows.group_by("product_id", "dt")
        .agg(stores=pl.len(), zero_stores=IS_ZERO.sum())
        .filter(pl.col("zero_stores") > 0)
        .with_columns(share=pl.col("zero_stores") / pl.col("stores"))
        .sort("product_id", "dt")
        .collect(engine="streaming")
    )


def summarise_spread(spread: pl.DataFrame, widespread: float) -> dict[str, float]:
    """A product sold in one store always has a share of 100%, so those are counted apart."""
    several = pl.col("stores") > 1
    share = pl.col("share").filter(several)
    return spread.select(
        product_days=pl.len(),
        in_one_store_only=(~several).sum(),
        mean=share.mean(),
        median=share.median(),
        one_store_shows_zero=(pl.col("zero_stores") == 1).filter(several).mean(),
        widespread=(share >= widespread).mean(),
        every_store=(share == 1).mean(),
    ).row(0, named=True)


def zero_flags(rows: pl.LazyFrame) -> pl.DataFrame:
    """Rows with discount 0 beside all other rows."""
    hours = COUNTED_HOURS.stop - COUNTED_HOURS.start
    return (
        rows.group_by(zero=IS_ZERO)
        .agg(
            activity=(pl.col("activity_flag") == 1).mean(),
            days_with_a_stockout=(FLAGGED_HOURS > 0).mean(),
            hours_out=FLAGGED_HOURS.mean() / hours,
        )
        .sort("zero", descending=True)
        .collect(engine="streaming")
    )


@dataclass(frozen=True, slots=True)
class ZeroDiscount:
    extent: Mapping[str, float]
    levels: pl.DataFrame
    ratio: float | None
    runs: Mapping[str, float]
    spread: Mapping[str, float]
    flags: pl.DataFrame


def measure_zero_discount(
    rows: pl.LazyFrame, period: Sequence[str], widespread: float
) -> ZeroDiscount:
    return ZeroDiscount(
        extent=zero_extent(rows),
        levels=zero_sales_levels(rows),
        ratio=zero_sales_ratio(rows),
        runs=summarise_runs(zero_runs(rows), period),
        spread=summarise_spread(zero_spread(rows), widespread),
        flags=zero_flags(rows),
    )
