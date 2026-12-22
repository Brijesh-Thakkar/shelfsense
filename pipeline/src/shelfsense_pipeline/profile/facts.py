"""One small function per published fact. Each returns one number, and shares go from 0 to 1."""

import polars as pl

from shelfsense_pipeline.dataset.rules import is_missing
from shelfsense_pipeline.profile.hours import (
    measure,
)
from shelfsense_pipeline.schema import SALES_SCHEMA


def missing_values(rows: pl.LazyFrame) -> float:
    """Cells that are null, NaN or infinite. An hourly list counts as one cell."""
    return measure(rows, pl.sum_horizontal(is_missing(name).sum() for name in SALES_SCHEMA))
