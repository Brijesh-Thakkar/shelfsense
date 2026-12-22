"""Run a method on a hidden copy at weekly cutoffs, and put its answers next to the truth."""

from collections.abc import Sequence
from datetime import date

import polars as pl

from shelfsense_pipeline.features.panel import KEY
from shelfsense_pipeline.recovery.recover import recover
from shelfsense_pipeline.recovery.settings import RecoverySettings


def recover_weekly(
    rows: pl.LazyFrame, cutoffs: Sequence[date], method: str, settings: RecoverySettings
) -> pl.DataFrame:
    """Each day comes from the first run that may see it. See decision 0010.

    The first run also gives all days before its week. They have a recovered value too, but the
    judge only scores the days it asked for.
    """
    parts, done = [], date.min
    for cutoff in cutoffs:
        found = recover(rows, cutoff, method, settings).filter(pl.col("dt") > done)
        parts.append(found.select(*KEY, "recovered", "lower", "upper"))
        done = cutoff
    return pl.concat(parts)


def score_days(truth: pl.DataFrame, recovered: pl.DataFrame) -> pl.DataFrame:
    """The hidden days with the truth and the recovered demand, one line each."""
    hidden = truth.filter(pl.col("hidden_hours") > 0)
    scored = hidden.join(
        recovered, on=KEY, how="left", validate="1:1", maintain_order="left"
    ).with_columns(pl.col("truth").cast(pl.Float64))
    if scored["recovered"].null_count():
        raise ValueError("a hidden day has no recovered demand: a cutoff is missing")
    return scored
