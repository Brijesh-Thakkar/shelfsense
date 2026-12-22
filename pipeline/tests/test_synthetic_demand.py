"""True demand must move with everything the real demand moves with."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.demand import day_factors, draw_levels, expect_daily


def test_levels_differ_by_product_and_store(tiny_config: SyntheticConfig) -> None:
    stores, products = np.divmod(np.arange(100 * 100), 100)
    series = pl.DataFrame({"store_id": stores, "product_id": products})

    levels = draw_levels(series, tiny_config.demand, np.random.default_rng(0)).reshape(100, 100)

    assert levels.min() > 0
    assert levels.mean() == pytest.approx(tiny_config.demand.daily_mean, rel=0.2)
    # Averages over 100 pairs would be nearly equal if products and stores had no effect.
    assert levels.mean(axis=0).std() > 0.2 * levels.mean()
    assert levels.mean(axis=1).std() > 0.1 * levels.mean()


def test_days_follow_the_week_and_grow(tiny_config: SyntheticConfig) -> None:
    config = tiny_config.demand
    monday = date(2024, 4, 1)

    factors = day_factors([monday + timedelta(days=n) for n in range(92)], 92, config)

    assert factors[0] == pytest.approx(config.weekday_factors[0])
    assert factors[91] == pytest.approx(config.weekday_factors[0] * config.growth)
    assert factors[5] > factors[4] > factors[3]  # Saturday, Friday, Thursday


def test_a_discount_raises_expected_demand(tiny_config: SyntheticConfig) -> None:
    expected = expect_daily(
        np.array([1.0, 2.0]),
        np.array([1.0, 1.5]),
        np.array([[1.0, 1.0], [1.0, 0.5]]),
        tiny_config.demand,
    )

    assert expected[0].tolist() == [1.0, 1.5]
    assert expected[1, 0] == 2.0
    assert expected[1, 1] > 3.0
