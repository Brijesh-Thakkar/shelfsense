"""Stockouts must come from stock running out, never from a flag drawn by itself."""

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.stock import (
    draw_deliveries,
    draw_leaks,
    draw_morning_stock,
    sell_until_empty,
)
from shelfsense_pipeline.synthetic.types import Ints

# Small amounts, so that stock often meets demand exactly.
day = st.lists(st.integers(0, 5), min_size=24, max_size=24)
NOTHING = [0] * 24
ONE_EACH_HOUR = [1] * 24


def morning(stock: int) -> list[int]:
    return [stock, *[0] * 23]


@given(demand=day, deliveries=day | st.integers(0, 60).map(morning))
@example(demand=ONE_EACH_HOUR, deliveries=NOTHING)
@example(demand=NOTHING, deliveries=morning(5))
@example(demand=NOTHING, deliveries=NOTHING)
@example(demand=ONE_EACH_HOUR, deliveries=morning(24))
@example(demand=[2] * 24, deliveries=[1, 50, *[0] * 22])
def test_selling_follows_the_stock(demand: list[int], deliveries: list[int]) -> None:
    wanted, delivered = np.array(demand), np.array(deliveries)

    sales, out = sell_until_empty(wanted, delivered)

    lost = sales < wanted
    assert (sales >= 0).all()
    assert (sales <= wanted).all()
    assert (sales.cumsum() <= delivered.cumsum()).all()
    assert (sales[out] == 0).all()
    # Lost demand always leaves a flag: on that hour, or on the next if the item ran out during it.
    assert (out[:-1] | out[1:])[lost[:-1]].all()


@given(demand=day, stock=st.integers(0, 60))
def test_without_later_deliveries_a_flag_means_an_empty_shelf(
    demand: list[int], stock: int
) -> None:
    sales, out = sell_until_empty(np.array(demand), np.array(morning(stock)))

    left_at_start = stock - sales.cumsum() + sales
    assert (out == (left_at_start == 0)).all()


def sell(demand: list[int], stock: int) -> tuple[Ints, list[int]]:
    sales, out = sell_until_empty(np.array(demand), np.array(morning(stock)))
    return sales, np.flatnonzero(out).tolist()


def test_no_stock_is_out_all_day() -> None:
    sales, flagged = sell(ONE_EACH_HOUR, stock=0)

    assert sales.sum() == 0
    assert flagged == list(range(24))


def test_no_demand_never_runs_out() -> None:
    assert sell(NOTHING, stock=1)[1] == []


def test_stock_equal_to_demand_sells_everything_then_flags() -> None:
    demand = [2] * 10 + [0] * 14

    sales, flagged = sell(demand, stock=20)

    assert sales.tolist() == demand
    assert flagged == list(range(10, 24))


def test_the_run_out_hour_is_partly_served_and_not_flagged() -> None:
    sales, flagged = sell([3] * 24, stock=10)

    assert sales[:5].tolist() == [3, 3, 3, 1, 0]
    assert flagged == list(range(4, 24))


def test_a_delivery_ends_a_stockout() -> None:
    deliveries = morning(2)
    deliveries[12] = 100

    sales, out = sell_until_empty(np.array(ONE_EACH_HOUR), np.array(deliveries))

    assert np.flatnonzero(out).tolist() == list(range(2, 12))
    assert sales[12:].tolist() == [1] * 12


def test_morning_stock_is_whole_steps_near_expected_demand(tiny_config: SyntheticConfig) -> None:
    config, quantity = tiny_config.stock, tiny_config.quantity

    stock = draw_morning_stock(np.full((200, 97), 50.0), config, quantity, np.random.default_rng(0))

    assert (stock % quantity.units_per_step == 0).all()
    assert np.median(stock[stock > 0]) / quantity.units_per_item == pytest.approx(
        50 * config.cover_median, rel=0.05
    )
    assert (stock == 0).mean() == pytest.approx(config.empty_morning_share, abs=0.01)


def test_some_days_get_one_later_delivery(tiny_config: SyntheticConfig) -> None:
    config = tiny_config.stock

    deliveries = draw_deliveries(
        np.ones((200, 97)), config, tiny_config.quantity, np.random.default_rng(0)
    )

    later = deliveries[:, :, 1:] > 0
    hours = np.flatnonzero(later.any(axis=(0, 1))) + 1
    assert later.sum(axis=2).max() == 1
    assert later.any(axis=2).mean() == pytest.approx(config.restock_share, abs=0.02)
    assert (hours[0], hours[-1]) == (config.restock_first_hour, config.restock_last_hour)


def test_a_few_flagged_hours_leak_a_small_sale(tiny_config: SyntheticConfig) -> None:
    config, step = tiny_config.stock, tiny_config.quantity.units_per_step
    out = np.zeros((100, 97, 24), dtype=np.bool_)
    out[:, :, 12:] = True

    leaks = draw_leaks(out, config, tiny_config.quantity, np.random.default_rng(0))

    assert (leaks[~out] == 0).all()
    assert set(np.unique(leaks)) == {step * n for n in range(config.leak_max_steps + 1)}
    assert (leaks[out] > 0).mean() == pytest.approx(config.leak_share, abs=0.005)
