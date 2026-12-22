"""How the spread of a day's sales grows with its expected demand. See docs/decisions/0017."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.recovery.history import Floats
from shelfsense_pipeline.recovery.settings import SpreadSettings

# A variance of 0 has no logarithm. It happens only when nothing was ever sold.
SMALLEST_VARIANCE: Final = 1e-9


@dataclass(frozen=True, slots=True)
class Spread:
    """Variance of a full day's sales around expected demand: scale x expected ** power."""

    scale: float
    power: float

    def variance(self, expected: Floats) -> Floats:
        found: Floats = self.scale * expected**self.power
        return found

    def noise(self, expected: Floats, trust: Floats) -> Floats:
        """phi: the part of the variance that is chance within a day, per unit of demand.

        The whole variance is phi x expected x (1 + 1 / k). The rest is days being different.
        """
        found: Floats = self.variance(expected) / expected * trust / (trust + 1)
        return found


def by_level(sales: Floats, expected: Floats, groups: int) -> pl.DataFrame:
    """The real variance around expected demand, in groups of equal size by expected demand."""
    return (
        pl.DataFrame({"expected": expected, "error": (sales - expected) ** 2})
        .with_columns(group=(pl.col("expected").rank("ordinal") - 1) * groups // pl.len())
        .group_by("group")
        .agg(days=pl.len(), expected=pl.col("expected").mean(), variance=pl.col("error").mean())
        .sort("group")
    )


def fit_spread(sales: Floats, expected: Floats, settings: SpreadSettings) -> Spread:
    """A straight line through the logarithms of the group averages.

    With too few days for a line, the variance is a fixed multiple of expected demand.
    """
    if not len(sales):
        return Spread(1, 1)
    if len(sales) < settings.minimum_days:
        ratio = ((sales - expected) ** 2).sum() / expected.sum()
        return Spread(max(float(ratio), SMALLEST_VARIANCE), 1)
    found = by_level(sales, expected, settings.groups)
    variance = found["variance"].to_numpy().clip(min=SMALLEST_VARIANCE)
    power, height = np.polyfit(np.log(found["expected"].to_numpy()), np.log(variance), 1)
    return Spread(float(np.exp(height)), float(power))
