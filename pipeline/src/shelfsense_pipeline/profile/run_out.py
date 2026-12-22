"""What happens around the moment an item runs out (DATA-4)."""

from dataclasses import dataclass

import polars as pl

from shelfsense_pipeline.profile.hours import STOCK_HOURS, is_out, sale


@dataclass(frozen=True, slots=True)
class RunOut:
    """Over the days that open in stock at hour 6 and are flagged later, by hour 21."""

    days: int
    first_flagged_hour_with_a_sale: float
    hour_before_with_a_sale: float


def first_flagged_hour() -> pl.Expr:
    """The first out-of-stock hour from 6 to 21, or null when there is none."""
    return pl.coalesce(pl.when(is_out(hour)).then(pl.lit(hour)) for hour in STOCK_HOURS)


def measure_run_out(rows: pl.LazyFrame) -> RunOut:
    first = pl.col("first")
    found = (
        rows.with_columns(first=first_flagged_hour())
        .filter(first > STOCK_HOURS.start)
        .select(
            days=pl.len(),
            first_flagged_hour_with_a_sale=(sale(first) > 0).mean(),
            hour_before_with_a_sale=(sale(first - 1) > 0).mean(),
        )
        .collect(engine="streaming")
    )
    return RunOut(**found.row(0, named=True))
