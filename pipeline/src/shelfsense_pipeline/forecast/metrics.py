"""The scores of a forecast (FC-6 and FC-7). Each one is a sum divided by another.

So the store bootstrap of the recovery judge can resample them. The rows hold `truth`, `point`, one
column per quantile, and `never_flagged`: whether the truth is known (docs/decisions/0012).
"""

from collections.abc import Sequence
from typing import Final

import polars as pl

from shelfsense_pipeline.forecast.quantiles import POINT, column
from shelfsense_pipeline.forecast.settings import Interval
from shelfsense_pipeline.judge.metrics import COVERAGE, WAPE, WPE, Metrics

PINBALL: Final = "pinball"
WIDTH: Final = "width"
COVERAGE_LOW: Final = "coverage_low"
COVERAGE_HIGH: Final = "coverage_high"

TRUTH: Final[pl.Expr] = pl.col("truth")


def pinball(level: float) -> pl.Expr:
    """Too low costs `level` per unit, and too high costs 1 - `level`."""
    missing = TRUTH - pl.col(column(level))
    return pl.max_horizontal(level * missing, (level - 1) * missing)


def below(level: float) -> str:
    """The share of days at or below one quantile."""
    return f"below_{column(level)}"


def forecast_metrics(levels: Sequence[float], interval: Interval) -> Metrics:
    lower, upper = pl.col(column(interval.lower)), pl.col(column(interval.upper))
    error, known = pl.col(POINT) - TRUTH, pl.col("never_flagged")
    rows = TRUTH.is_not_null().cast(pl.Float64)
    inside = TRUTH.is_between(lower, upper)

    def share(hit: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        return hit.cast(pl.Float64), rows

    return {
        WAPE: (error.abs(), TRUTH),
        WPE: (error, TRUTH),
        PINBALL: (pl.mean_horizontal(pinball(level) for level in levels), rows),
        COVERAGE: share(inside),
        WIDTH: (upper - lower, rows),
        # FC-6. With a stockout, demand is at least the sales. Sales above the range are a sure
        # miss. All else is unknown: a miss for the low end, and a hit for the high end.
        COVERAGE_LOW: share(known & inside),
        COVERAGE_HIGH: share(pl.when(known).then(inside).otherwise(upper >= TRUTH)),
        **{below(level): share(pl.col(column(level)) >= TRUTH) for level in levels},
    }


def weighted(metrics: Metrics) -> Metrics:
    """The same scores, where each day counts as much as its `weight`."""
    weight = pl.col("weight")
    return {name: (above * weight, below * weight) for name, (above, below) in metrics.items()}
