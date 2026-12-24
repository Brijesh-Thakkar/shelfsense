"""Intervals from a bootstrap that resamples whole stores, because days of one store are alike.

Every metric is one sum divided by another. So a store is described by its own two sums, and a
resample of stores is a weighted sum of them.
"""

from dataclasses import dataclass, field
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.gates.settings import Bootstrap
from shelfsense_pipeline.judge.metrics import METRICS, Metrics, measure
from shelfsense_pipeline.recovery.history import Floats

STORE: Final = "store_id"


@dataclass(frozen=True, slots=True)
class Score:
    """A value and the ends of its interval. None when there is too little to work it out."""

    value: float | None
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True, slots=True)
class StoreBootstrap:
    """The same resampled stores for every score, so that methods are compared on equal terms.

    `times` says how often each store was drawn: one line per resample, one column per store.
    """

    stores: pl.Series
    times: Floats
    confidence: float
    minimum_stores: int
    # The scores of recovery, unless a caller brings others.
    metrics: Metrics = field(default_factory=lambda: METRICS)

    @classmethod
    def draw(
        cls,
        stores: pl.Series,
        settings: Bootstrap,
        confidence: float,
        metrics: Metrics = METRICS,
    ) -> StoreBootstrap:
        known = stores.unique().sort()
        rng = np.random.default_rng(settings.seed)
        times = rng.multinomial(len(known), [1 / len(known)] * len(known), settings.resamples)
        return cls(known, times.astype(np.float64), confidence, settings.minimum_stores, metrics)

    def resample(self, scored: pl.DataFrame, metric: str) -> Floats:
        """The metric in every resample. NaN where the drawn stores have nothing to divide by."""
        above, below = self.metrics[metric]
        found = scored.group_by(STORE).agg(above=above.sum(), below=below.sum())
        lines = self.stores.to_frame(STORE).join(found, on=STORE, how="left", maintain_order="left")
        sums = lines.select(pl.col("above", "below").fill_null(0).cast(pl.Float64)).to_numpy()
        total, base = (self.times @ sums).T
        values: Floats = np.divide(total, base, out=np.full_like(base, np.nan), where=base > 0)
        return values

    def interval(self, values: Floats, stores: int) -> tuple[float | None, float | None]:
        values = values[np.isfinite(values)]
        if stores < self.minimum_stores or not len(values):
            return None, None
        tail = (1 - self.confidence) / 2
        low, high = np.quantile(values, [tail, 1 - tail])
        return float(low), float(high)

    def score(self, scored: pl.DataFrame, metric: str) -> Score:
        stores = scored[STORE].n_unique()
        return Score(
            measure(scored, metric, self.metrics),
            *self.interval(self.resample(scored, metric), stores),
        )

    def difference(self, one: pl.DataFrame, other: pl.DataFrame, metric: str) -> Score:
        """`one` minus `other`, two methods on the same days."""
        first, second = (measure(days, metric, self.metrics) for days in (one, other))
        if first is None or second is None:
            return Score(None)
        values = self.resample(one, metric) - self.resample(other, metric)
        return Score(first - second, *self.interval(values, one[STORE].n_unique()))
