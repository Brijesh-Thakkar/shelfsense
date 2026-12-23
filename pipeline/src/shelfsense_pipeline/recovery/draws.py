"""The range of a day's demand, and random draws from it (REC-4). See docs/decisions/0017.

Two things are unknown: the demand rate of the day, and what chance does with it. The rate follows a
gamma distribution around the blended rate of R2. Given the rate, the missing sales are a Poisson
number of steps of size phi. Together, the number of steps is negative binomial.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import nbinom

from shelfsense_pipeline.recovery.history import Floats, History


@dataclass(frozen=True, slots=True)
class DemandRange:
    """What decides the demand of each day: S, P, mu, k and phi."""

    sales: Floats
    share: Floats
    expected: Floats
    trust: Floats
    noise: Floats

    def at(self, level: float | Floats) -> Floats:
        """The demand that the day stays below with a chance of `level`, one number or one per day.

        A day that was seen in full has no missing sales, so it gives its own sales at any level.
        """
        demand = self.sales.astype(np.float64)
        part = self.share < 1
        sales, share, expected, trust, noise = (
            values[part]
            for values in (self.sales, self.share, self.expected, self.trust, self.noise)
        )
        steps = nbinom.ppf(
            level[part] if isinstance(level, np.ndarray) else level,
            (trust * expected + sales) / noise,
            (trust + share) / (trust + 1),
        )
        demand[part] += noise * steps
        return demand


def random_levels(history: History, seed: int) -> Floats:
    """One random number between 0 and 1 per line. Each date has its own generator.

    So a day gets the same numbers whether or not later days exist.
    """
    dates = history.days["dt"].unique().sort()
    series = len(history.days) // len(dates)
    by_day = [np.random.default_rng([seed, day.toordinal()]).random(series) for day in dates]
    # The history is sorted by series and then by day.
    return np.stack(by_day, axis=1).ravel()


def draw(days: DemandRange, history: History, seeds: Sequence[int]) -> Floats:
    """One draw per seed, in columns."""
    return np.stack([days.at(random_levels(history, seed)) for seed in seeds], axis=1)
