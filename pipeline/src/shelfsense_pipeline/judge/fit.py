"""Choose the random factor so that pretend run-outs look like the real ones (REC-5).

Two things are matched: when stock runs out during the day, and how often it does.
"""

from dataclasses import dataclass
from itertools import starmap
from statistics import NormalDist
from typing import Final

import numpy as np

from shelfsense_pipeline.judge.settings import Factor, FitSettings
from shelfsense_pipeline.profile.hours import STOCK_HOURS
from shelfsense_pipeline.recovery.history import Bools, Floats

# As in DATA-4, a run-out day is in stock at hour 6 and has its first flag in one of these hours.
RUN_OUT_HOURS: Final = STOCK_HOURS[1:]

# The grid for the logarithm of sales divided by the base level, and for the normal curve.
LOG_EDGES: Final = np.linspace(-8, 8, 1601)
NORMAL_POINTS: Final = np.linspace(-8, 8, 3201)
NORMAL_SHARES: Final = np.array([NormalDist().cdf(point) for point in NORMAL_POINTS])


@dataclass(frozen=True, slots=True)
class RunOuts:
    """`by_hour` is the share of run-out days whose first flag comes at or before each hour.

    `rate` is the share of the days in stock at hour 6 that are run-out days.
    """

    by_hour: Floats
    rate: float

    def gap(self, other: RunOuts) -> float:
        """The largest gap between the two cumulative curves."""
        return float(np.abs(self.by_hour - other.by_hour).max())


def count_run_outs(flagged: Bools) -> RunOuts:
    """The run-outs that these flags show, whether real or pretended."""
    counted = flagged[:, STOCK_HOURS.start : STOCK_HOURS.stop]
    first = np.where(counted.any(axis=1), counted.argmax(axis=1), len(STOCK_HOURS))
    days = np.bincount(first, minlength=len(STOCK_HOURS) + 1)
    # Place 0 is hour 6, and the last place holds the days without a flag.
    run_outs = days[1:-1]
    return RunOuts(run_outs.cumsum() / run_outs.sum(), run_outs.sum() / days[1:].sum())


class Expected:
    """The run-outs to expect from a factor, worked out without drawing any random number.

    Stock is gone after an hour when the factor is at most the sales up to then, divided by the base
    level. For a log-normal factor the chance of that is a normal share, averaged over all days.
    """

    def __init__(self, sales: Floats, base: Floats) -> None:
        sold = np.cumsum(sales, axis=1)[:, : STOCK_HOURS.stop - 1] / base[:, None]
        # No sale yet: no stock can run out, so it belongs far below the grid.
        logs = np.log(sold, out=np.full_like(sold, -np.inf), where=sold > 0)
        self.middles = (LOG_EDGES[1:] + LOG_EDGES[:-1]) / 2
        counts = [np.histogram(hour, LOG_EDGES)[0] for hour in logs.T]
        self.shares = np.stack(counts) / len(sales)

    def run_outs(self, factor: Factor) -> RunOuts:
        points = (self.middles - factor.center) / factor.spread
        gone_after = self.shares @ np.interp(points, NORMAL_POINTS, NORMAL_SHARES)
        # Gone after hour 5 means a flag at hour 6 already.
        early, after = gone_after[STOCK_HOURS.start - 1], gone_after[STOCK_HOURS.start :]
        found = after - early
        return RunOuts(found / max(found[-1], np.finfo(float).tiny), found[-1] / (1 - early))


def fit_factor(expected: Expected, real: RunOuts, settings: FitSettings) -> Factor:
    """The factor whose worst mismatch is smallest, over a grid. The first one wins a tie.

    A mismatch is the largest gap between the two curves, or the gap between the two rates.
    """

    def mismatch(factor: Factor) -> float:
        found = expected.run_outs(factor)
        return max(found.gap(real), abs(found.rate - real.rate))

    def grid(low: float, high: float) -> list[float]:
        steps = round((high - low) / settings.step)
        return [round(low + step * settings.step, 6) for step in range(steps + 1)]

    pairs = (
        (center, spread)
        for center in grid(settings.center.min, settings.center.max)
        for spread in grid(settings.spread.min, settings.spread.max)
    )
    return min(starmap(Factor, pairs), key=mismatch)
