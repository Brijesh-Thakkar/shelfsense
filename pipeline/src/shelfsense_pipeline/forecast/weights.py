"""How much an in-stock day counts, so that quiet days no longer speak for all days.

Busy days run out more often, so the days that stay in stock are the quiet ones. Inverse probability
of censoring weighting repairs that: a day counts 1 / P(stock would have lasted for a demand this
high). It assumes that, apart from the scale, stock does not follow the surprises in demand. See
docs/decisions/0025.
"""

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.forecast.quantiles import MEDIAN, points
from shelfsense_pipeline.gates.settings import WeightSettings
from shelfsense_pipeline.recovery.history import Bools, Floats

WEIGHT: Final = "weight"


def stock_lasts(amount: Floats, ran_out: Bools) -> Floats:
    """P(stock > amount) for each day, by Kaplan-Meier.

    Where stock ran out, `amount` is the stock level. Elsewhere stock was higher than `amount`. So
    a day in stock still counts as a day that could have run out at its own amount.
    """
    levels, place = np.unique(amount, return_inverse=True)
    days = np.bincount(place, minlength=len(levels))
    gone = np.bincount(place[ran_out], minlength=len(levels))
    at_risk = np.cumsum(days[::-1])[::-1]
    lasts: Floats = np.cumprod(1 - gone / at_risk)
    return lasts[place]


def average_median(frames: Mapping[str, pl.DataFrame], models: Sequence[str]) -> Floats:
    """The average of the medians of some models, day by day. The frames hold the same days."""
    medians = [frames[model].select(points([0.5])[MEDIAN]).to_series() for model in models]
    average: Floats = np.mean([median.to_numpy() for median in medians], axis=0)
    return average


def day_weights(days: pl.DataFrame, median: Floats, settings: WeightSettings) -> pl.Series:
    """One weight per row of `days`, which must hold the flagged days too. Those get 0.

    `days` has `truth` (the sales), `never_flagged` and `tier`. The stock level is estimated from
    these rows and no others, for each tier alone.
    """
    amount = days["truth"].to_numpy() / np.maximum(median, settings.smallest_scale)
    in_stock, tiers = days["never_flagged"].to_numpy(), days["tier"].to_numpy()
    weights = np.zeros(days.height)
    for tier in days["tier"].unique():
        own = tiers == tier
        lasts = stock_lasts(amount[own], ~in_stock[own])
        # Above 0 for every day in stock, because such a day never ran out at its own amount.
        weights[own] = np.divide(1, lasts, out=np.zeros_like(lasts), where=in_stock[own])
    return pl.Series(WEIGHT, np.minimum(weights, settings.largest_weight))
