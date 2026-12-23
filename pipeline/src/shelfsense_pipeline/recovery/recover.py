"""The one way to recover demand, for every method."""

from collections.abc import Mapping
from datetime import date
from typing import Final

import polars as pl

from shelfsense_pipeline.recovery.exposure import measure_exposure
from shelfsense_pipeline.recovery.gamma_poisson import shrink
from shelfsense_pipeline.recovery.groups import make_groups
from shelfsense_pipeline.recovery.history import History, read_history
from shelfsense_pipeline.recovery.hourly import fill_hours
from shelfsense_pipeline.recovery.method import Evidence, Method, to_table
from shelfsense_pipeline.recovery.pattern import learn_pattern
from shelfsense_pipeline.recovery.raw_sales import raw_sales
from shelfsense_pipeline.recovery.scaling import scale_up
from shelfsense_pipeline.recovery.settings import RecoverySettings

METHODS: Final[Mapping[str, Method]] = {
    "r0": raw_sales,
    "r1": scale_up,
    "r2": shrink,
    "r3": fill_hours,
}


def weigh(history: History, settings: RecoverySettings, last_hour_exposure: float) -> Evidence:
    """S and P of every day, with the pattern learned from the same history."""
    groups = make_groups(history, settings.store_clusters)
    pattern = learn_pattern(history, groups, settings)
    sales, share = measure_exposure(
        history, pattern.by_group, groups.of_day, last_hour_exposure, settings
    )
    return Evidence(history, pattern.by_group, groups.of_day, sales, share)


def recover(
    rows: pl.LazyFrame, cutoff: date, method: str, settings: RecoverySettings
) -> pl.DataFrame:
    """One row per series and day up to `cutoff`, with the columns of `RECOVERED`.

    `rows` are raw rows and may hold later days. They are cut before anything else happens.
    """
    evidence = weigh(read_history(rows, cutoff), settings, settings.exposure_of(method))
    return to_table(evidence, METHODS[method](evidence, settings))
