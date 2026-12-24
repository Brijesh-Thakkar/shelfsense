"""WAPE, WPE and coverage on daily totals (REC-6). Each one is a sum divided by another."""

from collections.abc import Mapping
from typing import Final

import polars as pl

# What each metric divides by what.
type Metrics = Mapping[str, tuple[pl.Expr, pl.Expr]]

WAPE: Final = "wape"
WPE: Final = "wpe"
COVERAGE: Final = "coverage"

ERROR: Final[pl.Expr] = pl.col("recovered") - pl.col("truth")
HAS_INTERVAL: Final[pl.Expr] = pl.col("lower").is_not_null() & pl.col("upper").is_not_null()
INSIDE: Final[pl.Expr] = pl.col("truth").is_between(pl.col("lower"), pl.col("upper"))

METRICS: Final[Metrics] = {
    WAPE: (ERROR.abs(), pl.col("truth")),
    WPE: (ERROR, pl.col("truth")),
    COVERAGE: ((HAS_INTERVAL & INSIDE).cast(pl.Float64), HAS_INTERVAL.cast(pl.Float64)),
}


def measure(scored: pl.DataFrame, metric: str, metrics: Metrics = METRICS) -> float | None:
    """The metric over all rows. By default they hold `truth`, `recovered`, `lower` and `upper`."""
    above, below = metrics[metric]
    total, base = scored.select(above.sum().alias("above"), below.sum().alias("below")).row(0)
    return float(total / base) if base else None
