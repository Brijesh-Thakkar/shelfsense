"""The seven quantiles of a forecast: their columns, their order, and one number out of them."""

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.recovery.history import Floats

POINT: Final = "point"
MEDIAN: Final = "median"
MEAN: Final = "mean"


def column(level: float) -> str:
    """`q05` for 0.05."""
    return f"q{round(level * 100):02d}"


def in_order(values: Floats) -> Floats:
    """FC-4: quantiles never cross and never go below 0. They are on the last axis."""
    if not np.isfinite(values).all():
        raise ValueError("a forecast is not a number")
    ordered: Floats = np.maximum(np.sort(values, axis=-1), 0)
    return ordered


def points(levels: Sequence[float]) -> Mapping[str, pl.Expr]:
    """The ways to turn the quantiles into one number."""
    return {
        MEDIAN: pl.col(column(0.5)),
        MEAN: pl.mean_horizontal(column(level) for level in levels),
    }
