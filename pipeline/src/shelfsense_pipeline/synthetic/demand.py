"""True demand by series, day and hour: what customers wanted, before any stockout."""

from datetime import date

import numpy as np
import polars as pl

from shelfsense_pipeline.schema import HOURS_PER_DAY
from shelfsense_pipeline.synthetic.config import DemandConfig
from shelfsense_pipeline.synthetic.types import Floats


def draw_levels(series: pl.DataFrame, config: DemandConfig, rng: np.random.Generator) -> Floats:
    """Expected first-day demand of each series: some products and stores sell more."""

    def factors(spread: float, count: int) -> Floats:
        # The shift keeps the average factor at 1.
        return rng.lognormal(-(spread**2) / 2, spread, count)

    product = series["product_id"].to_numpy()
    store = series["store_id"].to_numpy()
    by_product: Floats = factors(config.product_spread, product.max() + 1)[product]
    by_store: Floats = factors(config.store_spread, store.max() + 1)[store]
    by_series = factors(config.series_spread, series.height)
    return config.daily_mean * by_product * by_store * by_series


def day_factors(days: list[date], train_days: int, config: DemandConfig) -> Floats:
    """The weekly pattern times steady growth, which carries on after the training days."""
    weekday: Floats = np.array(config.weekday_factors)[[day.weekday() for day in days]]
    growth: Floats = config.growth ** (np.arange(len(days)) / (train_days - 1))
    return weekday * growth


def expect_daily(
    levels: Floats, factors: Floats, discounts: Floats, config: DemandConfig
) -> Floats:
    """Expected demand by series and day. A lower price sells more."""
    lift: Floats = discounts**-config.discount_elasticity
    expected: Floats = levels[:, None] * factors * lift
    return expected


def hour_shares(config: DemandConfig) -> Floats:
    """The share of a day's demand that falls in each hour."""
    weights = np.array(config.hour_weights)
    if len(weights) != HOURS_PER_DAY or weights[-1] != 0:
        raise ValueError("hour_weights needs 24 values, and the last must be 0")
    shares: Floats = weights / weights.sum()
    return shares
