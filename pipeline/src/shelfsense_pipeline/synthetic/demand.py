"""True demand by series, day and hour: what customers wanted, before any stockout."""

from collections.abc import Sequence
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


def draw_busy_days(
    shape: tuple[int, int], config: DemandConfig, rng: np.random.Generator
) -> Floats:
    """A random factor per series and day, 1 on average. Nobody can know it beforehand."""
    return rng.gamma(config.day_shape, 1 / config.day_shape, shape)


def draw_demand(
    expected: Floats,
    busy_day: Floats,
    shares: Floats,
    config: DemandConfig,
    quantity: QuantityConfig,
    rng: np.random.Generator,
) -> Ints:
    """True demand in units, by series, day and hour. The average is the expected demand."""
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


def draw_quantiles(
    expected: Floats,
    levels: Sequence[float],
    draws: int,
    config: DemandConfig,
    quantity: QuantityConfig,
    rng: np.random.Generator,
) -> Floats:
    """The quantiles of a day's demand, for someone who knows how demand is made but not its luck.

    One line per value of `expected`, from that many random days each. It is the perfect forecast.
    """
    shares = hour_shares(config)
    found = []
    # In parts, because every draw holds 24 hours.
    for part in np.array_split(expected, max(len(expected) // 250, 1)):
        same = np.repeat(part[:, None], draws, axis=1)
        demand = draw_demand(
            same, draw_busy_days(same.shape, config, rng), shares, config, quantity, rng
        )
        days = add_uneven_amounts(demand, config, quantity, rng).sum(axis=2)
        found.append(np.quantile(days, levels, axis=1).T)
    quantiles: Floats = np.concatenate(found) / quantity.units_per_item
    return quantiles
