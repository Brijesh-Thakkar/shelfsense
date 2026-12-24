"""Build the whole dataset from its settings."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from shelfsense_pipeline.synthetic.calendar import draw_weather, list_days, non_working_days
from shelfsense_pipeline.synthetic.catalogue import draw_products, draw_series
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
from shelfsense_pipeline.synthetic.promotions import (
    draw_activity,
    draw_discounts,
    record_discounts,
)
from shelfsense_pipeline.synthetic.stock import draw_deliveries, draw_leaks, sell_until_empty
from shelfsense_pipeline.synthetic.tables import list_rows, sales_table, true_demand_table
from shelfsense_pipeline.synthetic.types import Floats


@dataclass(frozen=True, slots=True)
class Dataset:
    """What the pipeline may see (`train` and `eval`), and the answers (`true_demand`).

    `expected` is the demand that the generator itself expects: one line per series, one column per
    day, in the order of `true_demand`.
    """

    train: pl.DataFrame
    eval: pl.DataFrame
    true_demand: pl.DataFrame
    expected: Floats


def generate(config: SyntheticConfig, rng: np.random.Generator) -> Dataset:
    """Draw demand first, then let limited stock hide part of it."""
    days = list_days(config.calendar)
    products = draw_products(config.size, config.catalogue, rng)
    series = draw_series(config.size, products, rng)
    weather = draw_weather(config.size.cities, len(days), config.weather, rng)
    discounts = draw_discounts(series.height, len(days), config.promotions, rng)

    levels = draw_levels(series, config.demand, rng)
    factors = day_factors(days, config.calendar.train_days, config.demand)
    expected = expect_daily(levels, factors, discounts, config.demand)
    busy_day = draw_busy_days(levels.shape + factors.shape, config.demand, rng)
    demand = draw_demand(
        expected, busy_day, hour_shares(config.demand), config.demand, config.quantity, rng
    )
    demand = add_uneven_amounts(demand, config.demand, config.quantity, rng)

    # With 0, as in the normal data, the shop knows no more than what is expected.
    foreseen = expected * busy_day**config.stock.follows_busy_days
    deliveries = draw_deliveries(foreseen, config.stock, config.quantity, rng)
    sales, out_of_stock = sell_until_empty(demand, deliveries)
    sales = sales + draw_leaks(out_of_stock, config.stock, config.quantity, rng)

    rows = list_rows(series, days)
    city = series["city_id"].to_numpy()
    observed = sales_table(
        rows,
        sales,
        out_of_stock,
        {
            "discount": record_discounts(discounts, config.promotions, rng),
            "holiday_flag": np.tile(non_working_days(days, config.calendar), (series.height, 1)),
            "activity_flag": draw_activity(discounts, config.promotions, rng),
            **{name: values[city] for name, values in weather.items()},
        },
        config.quantity,
    )
    is_train = pl.col("dt") < days[config.calendar.train_days].isoformat()
    return Dataset(
        train=observed.filter(is_train),
        eval=observed.filter(~is_train),
        true_demand=true_demand_table(rows, demand, config.quantity),
        expected=expected,
    )
