"""What really happened on the forecast days, and the groups that the tables show."""

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Final

import polars as pl

from shelfsense_pipeline.features.build import RAW_SALES
from shelfsense_pipeline.features.clean import FULL_PRICE
from shelfsense_pipeline.features.panel import KEY, SERIES
from shelfsense_pipeline.forecast.data import cut, flagged, series_tier
from shelfsense_pipeline.forecast.quantiles import POINT
from shelfsense_pipeline.recovery.settings import RecoverySettings

FULL: Final = "full price"
PRICE_OFF: Final = "price off"
RECORDED_ZERO: Final = "discount recorded as 0"
PRICES: Final = (FULL, PRICE_OFF, RECORDED_ZERO)


def price_status() -> pl.Expr:
    """The recorded price of the day. A 0 is a recording mistake, see docs/decisions/0008."""
    discount = pl.col("discount")
    return (
        pl.when(discount == 0)
        .then(pl.lit(RECORDED_ZERO))
        .when(discount < FULL_PRICE)
        .then(pl.lit(PRICE_OFF))
        .otherwise(pl.lit(FULL))
    )


def read_truth(
    rows: pl.LazyFrame,
    first_day: date,
    cutoffs: Sequence[int],
    days_ahead: int,
    recovery: RecoverySettings,
) -> pl.DataFrame:
    """One line per series and forecast day.

    `truth` is the day's sales. Only where `never_flagged` holds is it all that customers wanted.
    """
    parts = []
    for cutoff in cutoffs:
        as_of = first_day + timedelta(days=cutoff - 1)
        last = as_of + timedelta(days=days_ahead)
        known = cut(rows, rows, as_of, days_ahead)
        week = rows.filter(
            pl.col("dt") > as_of.isoformat(), pl.col("dt") <= last.isoformat()
        ).select(
            pl.col(SERIES).cast(pl.Int32),
            pl.col("dt").str.to_date(),
            cutoff=pl.lit(cutoff),
            truth=pl.col(RAW_SALES).cast(pl.Float64),
            never_flagged=~flagged(),
            day_stockout=pl.col("stock_hour6_22_cnt") > 0,
            price=price_status(),
        )
        tiers = series_tier(known, first_day, recovery.tiers, recovery.tier_level_decimals)
        parts.append(week.collect().join(tiers, on=SERIES, how="left", validate="m:1"))
    return pl.concat(parts).sort(KEY)


def with_truth(forecast: pl.DataFrame, truth: pl.DataFrame, point: pl.Expr) -> pl.DataFrame:
    """The forecasts next to the truth. Every forecast day needs exactly one forecast."""
    found = forecast.with_columns(
        point.alias(POINT), dt=pl.col("as_of") + pl.duration(days="horizon")
    )
    scored = truth.join(found, on=KEY, how="left", validate="1:1", maintain_order="left")
    if scored[POINT].null_count() or found.height != truth.height:
        raise ValueError("a forecast is missing, or is for a day that is not scored")
    return scored
