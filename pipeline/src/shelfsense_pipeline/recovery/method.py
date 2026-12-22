"""What every recovery method (R0 to R3) receives, returns, and may never break."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import KEY
from shelfsense_pipeline.recovery.history import TOTAL_SALES, Floats, History, Ints
from shelfsense_pipeline.recovery.settings import RecoverySettings

# One row per series and day. The last three columns are null for a method that has none.
RECOVERED: Final = pl.Schema(
    {
        "store_id": pl.Int32(),
        "product_id": pl.Int32(),
        "dt": pl.Date(),
        "observed_sales": pl.Float64(),
        "observed_share": pl.Float64(),
        "actual_sales": pl.Float64(),
        "recovered": pl.Float64(),
        "basis": pl.String(),
        "lower": pl.Float64(),
        "upper": pl.Float64(),
        "draws": pl.List(pl.Float64()),
    }
)


@dataclass(frozen=True, slots=True)
class Evidence:
    """The known days, with S and P of each. All arrays follow the lines of `history`.

    `shares` is the hourly pattern, one line per group, and `group` is the group of each day.
    """

    history: History
    shares: Floats
    group: Ints
    observed_sales: Floats
    observed_share: Floats

    @property
    def actual_sales(self) -> Floats:
        return self.history.days[TOTAL_SALES].to_numpy()


@dataclass(frozen=True, slots=True)
class Estimate:
    """Demand as one method sees it. `basis` says in one word where each mean came from.

    `draws` has one column per random draw.
    """

    mean: Floats
    basis: pl.Series
    lower: Floats | None = None
    upper: Floats | None = None
    draws: Floats | None = None


# A method that expects demand for a day may use only earlier days for it: see decision 0010.
type Method = Callable[[Evidence, RecoverySettings], Estimate]


def respect_sales(values: Floats, evidence: Evidence) -> Floats:
    """REC-1. A day seen in full keeps its sales, and no day goes below them."""
    sales, share = evidence.actual_sales, evidence.observed_share
    if values.ndim == 2:
        sales, share = sales[:, None], share[:, None]
    if not np.isfinite(values).all():
        raise ValueError("a method returned demand that is not a number")
    return np.where(share == 1, sales, np.maximum(values, sales))


def to_table(evidence: Evidence, estimate: Estimate) -> pl.DataFrame:
    """The recovered table. REC-1 is applied here, so no method can forget it."""

    def column(values: Floats | None) -> pl.Series | None:
        return None if values is None else pl.Series(respect_sales(values, evidence))

    draws = column(estimate.draws)
    return evidence.history.days.select(
        *KEY,
        observed_sales=pl.Series(evidence.observed_sales),
        observed_share=pl.Series(evidence.observed_share),
        actual_sales=pl.col(TOTAL_SALES),
        recovered=column(estimate.mean),
        basis=estimate.basis,
        lower=column(estimate.lower),
        upper=column(estimate.upper),
        draws=None if draws is None else draws.arr.to_list(),
    ).cast(RECOVERED)
