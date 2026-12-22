"""True demand by series, day and hour: what customers wanted, before any stockout."""

from datetime import date

import numpy as np
import polars as pl

from shelfsense_pipeline.schema import HOURS_PER_DAY
from shelfsense_pipeline.synthetic.config import DemandConfig, QuantityConfig
from shelfsense_pipeline.synthetic.types import Floats, Ints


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


def draw_demand(
    expected: Floats,
    shares: Floats,
    config: DemandConfig,
    quantity: QuantityConfig,
    rng: np.random.Generator,
) -> Ints:
    """True demand in units, by series, day and hour. The average is the expected demand."""
    busy_day = rng.gamma(config.day_shape, 1 / config.day_shape, expected.shape)
    hourly = (expected * busy_day)[:, :, None] * shares
    busy_hour = rng.gamma(config.hour_shape, 1 / config.hour_shape, hourly.shape)
    steps_per_item = quantity.units_per_item / quantity.units_per_step
    return rng.poisson(hourly * busy_hour * steps_per_item) * quantity.units_per_step


def add_uneven_amounts(
    demand: Ints, config: DemandConfig, quantity: QuantityConfig, rng: np.random.Generator
) -> Ints:
    """On a few days, move every amount off the usual step."""
    uneven_day = rng.random(demand.shape[:2]) < config.uneven_day_share
    extra = rng.integers(1, quantity.units_per_step, demand.shape)
    return demand + extra * (uneven_day[:, :, None] & (demand > 0))
