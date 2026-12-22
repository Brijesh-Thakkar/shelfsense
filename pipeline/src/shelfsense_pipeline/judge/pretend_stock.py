"""The pretend stock of each day: the base level times a random factor (REC-5)."""

from collections.abc import Callable
from datetime import date

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import KEY
from shelfsense_pipeline.judge.base_level import base_levels
from shelfsense_pipeline.judge.days import Days
from shelfsense_pipeline.judge.settings import PretendStock
from shelfsense_pipeline.recovery.history import Floats


def draw_by_day(
    rows: pl.DataFrame, seed: int, draw: Callable[[np.random.Generator, int], Floats]
) -> Floats:
    """One random number per row, made by `draw`. Each date has its own generator.

    So a day gets the same numbers whether or not later days exist.
    """
    # `rows` is sorted by day, and keeps the order of the series within each day.
    sizes = rows.group_by("dt", maintain_order=True).len()
    return np.concatenate(
        [
            draw(np.random.default_rng([seed, date.fromisoformat(day).toordinal()]), size)
            for day, size in sizes.iter_rows()
        ]
    )


def pretend_stock(rows: pl.LazyFrame, days: Days, settings: PretendStock) -> Floats:
    """The stock of each line of `days`. `rows` are all true rows, for the base levels.

    NaN where the day cannot get one: nothing says how much the product should sell in this store.
    """
    dates = days.rows["dt"].str.to_date()
    levels = base_levels(rows, dates[0], dates[-1], settings.days_before)
    if not levels.select(KEY).equals(days.rows.select(KEY)):
        raise ValueError("the base levels and the days must hold the same rows")
    base = levels["base"].to_numpy()
    center, spread = settings.factor.center, settings.factor.spread
    factors = draw_by_day(
        days.rows, settings.seed, lambda rng, size: rng.lognormal(center, spread, size)
    )
    return np.where(base > 0, base * factors, np.nan)
