"""Stock and stockouts: what the shop could sell, and what the dataset therefore shows."""

import numpy as np

from shelfsense_pipeline.schema import HOURS_PER_DAY
from shelfsense_pipeline.synthetic.config import QuantityConfig, StockConfig
from shelfsense_pipeline.synthetic.types import Bools, Floats, Ints


def sell_until_empty(demand: Ints, deliveries: Ints) -> tuple[Ints, Bools]:
    """Sell each day's stock hour by hour. Demand with no stock left is lost.

    Both inputs have hours on the last axis. A delivery arrives as its hour starts, and nothing is
    kept for the next day. An hour is out of stock when it starts with none, so the hour in which an
    item runs out is not flagged, although only part of its demand was served.

    A delivery waits one hour if the item ran out in the hour before. Otherwise that stockout would
    leave no flag, and the day would look fully stocked although sales were lost.
    """
    sales = np.zeros_like(demand)
    out_of_stock = np.zeros(demand.shape, dtype=np.bool_)
    on_hand = np.zeros(demand.shape[:-1], dtype=np.int64)
    waiting = np.zeros_like(on_hand)
    just_ran_out = np.zeros(on_hand.shape, dtype=np.bool_)
    for hour in range(demand.shape[-1]):
        waiting = waiting + deliveries[..., hour]
        on_hand = on_hand + np.where(just_ran_out, 0, waiting)
        waiting = np.where(just_ran_out, waiting, 0)
        out_of_stock[..., hour] = on_hand == 0
        sales[..., hour] = np.minimum(on_hand, demand[..., hour])
        on_hand = on_hand - sales[..., hour]
        just_ran_out = (on_hand == 0) & ~out_of_stock[..., hour]
    return sales, out_of_stock


def draw_morning_stock(
    expected: Floats, config: StockConfig, quantity: QuantityConfig, rng: np.random.Generator
) -> Ints:
    """Units on the shelf at the start of each day.

    The shop orders from expected demand, never from the demand that then happens, so busy days sell
    out more often.
    """
    cover = config.cover_median * rng.lognormal(0, config.cover_spread, expected.shape)
    steps_per_item = quantity.units_per_item / quantity.units_per_step
    steps = np.ceil(expected * cover * steps_per_item).astype(np.int64)
    arrives = rng.random(expected.shape) >= config.empty_morning_share
    return steps * arrives * quantity.units_per_step


def draw_deliveries(
    expected: Floats, config: StockConfig, quantity: QuantityConfig, rng: np.random.Generator
) -> Ints:
    """Units arriving by series, day and hour: morning stock, and sometimes a second delivery."""
    deliveries = np.zeros((*expected.shape, HOURS_PER_DAY), dtype=np.int64)
    deliveries[:, :, 0] = draw_morning_stock(expected, config, quantity, rng)
    steps_per_item = quantity.units_per_item / quantity.units_per_step
    steps = np.ceil(expected * config.restock_cover * steps_per_item).astype(np.int64)
    hours = rng.integers(
        config.restock_first_hour, config.restock_last_hour, expected.shape, endpoint=True
    )
    restocked = np.nonzero(rng.random(expected.shape) < config.restock_share)
    deliveries[*restocked, hours[restocked]] += steps[restocked] * quantity.units_per_step
    return deliveries


def draw_leaks(
    out_of_stock: Bools, config: StockConfig, quantity: QuantityConfig, rng: np.random.Generator
) -> Ints:
    """Small sales that the real files show in a few flagged hours. They ignore demand."""
    leaks = out_of_stock & (rng.random(out_of_stock.shape) < config.leak_share)
    steps = rng.integers(1, config.leak_max_steps, out_of_stock.shape, endpoint=True)
    return leaks * steps * quantity.units_per_step
