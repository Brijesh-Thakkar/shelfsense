"""The base of the pretend stock: what a series would sell, judged without its own sales.

It belongs to the judge. No recovery method may use it, or the test would favour that method.
"""

from datetime import date, timedelta
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import KEY, SERIES
from shelfsense_pipeline.recovery.history import TOTAL_SALES, Floats, Ints

# Leaving out a series by subtraction can leave a tiny rest where there should be 0.
DECIMALS: Final = 9


def without_own(values: Floats, group: Ints) -> Floats:
    """The total of the group, without the value of the series itself."""
    rest: Floats = np.round(np.bincount(group, weights=values)[group] - values, DECIMALS)
    return rest


def one_day(average: Floats, store: Ints, product: Ints) -> Floats:
    """The base level of each series, from its average daily sales over the previous days.

    First the average of the product in other stores. Then the size of this store: what its other
    products sell here, divided by what they sell on average in other stores. NaN when there is no
    other store, or no other product to measure the store by.
    """
    stores = without_own(np.ones_like(average), product)
    shared = stores > 0
    elsewhere = np.divide(
        without_own(average, product), stores, out=np.zeros_like(average), where=shared
    )
    here = without_own(average * shared, store)
    expected = without_own(elsewhere, store)
    known = shared & (expected > 0)
    size = np.divide(here, expected, out=np.full_like(average, np.nan), where=known)
    level: Floats = elsewhere * size
    return level


def base_levels(rows: pl.LazyFrame, first: date, last: date, days_before: int) -> pl.DataFrame:
    """One `base` for each series and day from `first` to `last`.

    The base of a day uses only the `days_before` days before it. NaN means that there is none.
    """
    start = first - timedelta(days=days_before)
    table = (
        rows.select(*KEY, TOTAL_SALES)
        .filter(pl.col("dt").is_between(pl.lit(start.isoformat()), pl.lit(last.isoformat())))
        .sort("dt", *SERIES)
        .collect(engine="streaming")
    )
    dates = table["dt"].unique().sort()
    if dates.is_empty() or dates[0] != start.isoformat() or table.height % len(dates):
        raise ValueError(f"every series needs every day from {start}")
    series = table[: table.height // len(dates)].select(SERIES)
    store, product = (np.unique(series[name], return_inverse=True)[1] for name in SERIES)
    # One line per day and one column per series.
    sales = table[TOTAL_SALES].to_numpy().reshape(len(dates), -1)
    levels = [
        one_day(sales[day - days_before : day].mean(axis=0), store, product)
        for day in range(days_before, len(dates))
    ]
    wanted = table[days_before * series.height :].select(KEY)
    return wanted.with_columns(base=pl.Series(np.concatenate(levels)))
