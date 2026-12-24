"""True demand must move with everything the real demand moves with."""

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.demand import (
    add_uneven_amounts,
    day_factors,
    draw_busy_days,
    draw_demand,
    draw_levels,
    expect_daily,
    hour_shares,
)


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


def test_hour_shares_add_up_to_one_day(tiny_config: SyntheticConfig) -> None:
    shares = hour_shares(tiny_config.demand)

    assert shares.shape == (24,)
    assert shares.sum() == pytest.approx(1)
    assert shares[8] > shares[14] > shares[3]


@pytest.mark.parametrize("weights", [[1.0] * 24, [1.0] * 22 + [0.0]])
def test_bad_hour_weights_are_rejected(weights: list[float], tiny_config: SyntheticConfig) -> None:
    with pytest.raises(ValueError, match="24 values"):
        hour_shares(replace(tiny_config.demand, hour_weights=weights))


def test_drawn_demand_averages_to_what_was_expected(tiny_config: SyntheticConfig) -> None:
    quantity, shares = tiny_config.quantity, hour_shares(tiny_config.demand)
    expected = np.full((200, 100), 1.5)

    rng = np.random.default_rng(0)
    busy_day = draw_busy_days(expected.shape, tiny_config.demand, rng)
    demand = draw_demand(expected, busy_day, shares, tiny_config.demand, quantity, rng)

    items = demand / quantity.units_per_item
    assert demand.shape == (200, 100, 24)
    assert demand.min() == 0
    assert (demand % quantity.units_per_step == 0).all()
    assert items.sum(axis=2).mean() == pytest.approx(1.5, rel=0.02)
    assert items.mean(axis=(0, 1)) == pytest.approx(1.5 * shares, abs=0.01)


def test_few_amounts_are_not_whole_steps(tiny_config: SyntheticConfig) -> None:
    quantity = tiny_config.quantity
    demand = np.tile([0, quantity.units_per_step], (200, 97, 12))

    uneven = add_uneven_amounts(demand, tiny_config.demand, quantity, np.random.default_rng(0))

    assert (uneven[demand == 0] == 0).all()
    assert (uneven >= demand).all()
    assert 0.01 < (uneven[demand > 0] % quantity.units_per_step > 0).mean() < 0.03
