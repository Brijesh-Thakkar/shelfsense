"""R1: scale the observed sales up by the usual share of the day that they represent."""

from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import SERIES
from shelfsense_pipeline.recovery.groups import CATEGORY
from shelfsense_pipeline.recovery.history import Floats
from shelfsense_pipeline.recovery.method import Estimate, Evidence, respect_sales
from shelfsense_pipeline.recovery.raw_sales import ACTUAL_SALES
from shelfsense_pipeline.recovery.settings import RecoverySettings

OBSERVED: Final = "observed"
SCALED: Final = "scaled"
SERIES_AVERAGE: Final = "series_average"
CATEGORY_MEDIAN: Final = "category_median"
# From the best to the last resort. The last is for a day with no usable day before it.
BASES: Final = (OBSERVED, SCALED, SERIES_AVERAGE, CATEGORY_MEDIAN, ACTUAL_SALES)


def series_averages(days: pl.DataFrame, minimum: int) -> pl.Series:
    """The mean demand of the series over its earlier days, or null when there are too few.

    `days` is sorted by series and day. Its `demand` is null on days that could not be scaled, and
    those days do not count.
    """
    demand = pl.col("demand")
    before = demand.fill_null(0).cum_sum().shift(1).over(SERIES)
    count = demand.is_not_null().cast(pl.Int64).cum_sum().shift(1).over(SERIES)
    return days.select(pl.when(count >= minimum).then(before / count)).to_series()


def category_medians(days: pl.DataFrame, wanted: pl.Series, minimum: int) -> pl.Series:
    """The median demand over all earlier days of the category, for the `wanted` days only.

    One median per date is slow for many dates, but few days ever get this far.
    """
    found = [
        days.filter(pl.col("dt") < day, pl.col("demand").is_not_null())
        .group_by(CATEGORY)
        .agg(median=pl.col("demand").median(), rows=pl.len())
        .filter(pl.col("rows") >= minimum)
        .select(CATEGORY, "median", dt=pl.lit(day))
        for day in days.filter(wanted)["dt"].unique().sort()
    ]
    if not found:
        return pl.repeat(None, days.height, dtype=pl.Float64, eager=True)
    asked = days.select(CATEGORY, "dt").with_columns(wanted=wanted)
    joined = asked.join(pl.concat(found), on=[CATEGORY, "dt"], how="left", maintain_order="left")
    return joined.select(pl.when("wanted").then("median")).to_series()


def scale_up(evidence: Evidence, settings: RecoverySettings) -> Estimate:
    """S / P. When P is too small to divide by, earlier days of the series or category stand in."""
    share = evidence.observed_share
    can_scale = share >= settings.smallest_share_to_scale
    scaled: Floats = np.divide(
        evidence.observed_sales, share, out=np.zeros_like(share), where=can_scale
    )
    days = evidence.history.days.select(
        *SERIES,
        "dt",
        CATEGORY,
        demand=pl.when(pl.Series(can_scale)).then(pl.Series(respect_sales(scaled, evidence))),
    )
    minimum = settings.minimum_rows
    average = series_averages(days, minimum.series_average)
    median = category_medians(
        days, days["demand"].is_null() & average.is_null(), minimum.category_median
    )
    found = days.select(
        mean=pl.coalesce("demand", average, median, pl.Series(evidence.actual_sales)),
        basis=pl.when(pl.Series(share == 1))
        .then(pl.lit(OBSERVED))
        .when(pl.col("demand").is_not_null())
        .then(pl.lit(SCALED))
        .when(average.is_not_null())
        .then(pl.lit(SERIES_AVERAGE))
        .when(median.is_not_null())
        .then(pl.lit(CATEGORY_MEDIAN))
        .otherwise(pl.lit(ACTUAL_SALES)),
    )
    return Estimate(found["mean"].to_numpy(), found["basis"])
