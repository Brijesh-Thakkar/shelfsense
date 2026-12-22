"""The true days that the judge holds, and the ordinary raw rows that it shows instead."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import SERIES
from shelfsense_pipeline.judge.run_out import Hiding
from shelfsense_pipeline.recovery.history import HOURLY, TOTAL_SALES, Bools, Floats
from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY, OUT_OF_STOCK, SALES_SCHEMA


@dataclass(frozen=True, slots=True)
class Days:
    """Raw rows sorted by day and then by series, with their hours as arrays."""

    rows: pl.DataFrame
    sales: Floats
    flagged: Bools

    @property
    def in_stock(self) -> Bools:
        """No flag in hours 6 to 21. These are the days that the judge may hide."""
        free: Bools = ~self.flagged[:, COUNTED_HOURS].any(axis=1)
        return free

    @property
    def never_flagged(self) -> Bools:
        """No flag in all 24 hours, so the day's total is a known truth. See decision 0012."""
        free: Bools = ~self.flagged.any(axis=1)
        return free


def read_days(rows: pl.LazyFrame, first: date, last: date) -> Days:
    """The rows from `first` to `last`, both included."""
    found = (
        rows.filter(pl.col("dt").is_between(pl.lit(first.isoformat()), pl.lit(last.isoformat())))
        .sort("dt", *SERIES)
        .collect(engine="streaming")
    )
    sales, status = (found[name].list.to_array(HOURS_PER_DAY).to_numpy() for name in HOURLY)
    return Days(found, sales, status == OUT_OF_STOCK)


def show(days: Days, hiding: Hiding) -> pl.DataFrame:
    """Raw rows without the hidden sales. All columns about sales and stock change together.

    A day with nothing hidden keeps its exact row.
    """
    touched = pl.Series(hiding.gone.any(axis=1) | (hiding.sales != days.sales).any(axis=1))
    flagged = days.flagged | hiding.gone
    # Adding up the hours can round upwards. Visible sales are never more than the truth.
    total = pl.min_horizontal(pl.Series(hiding.sales.sum(axis=1)), TOTAL_SALES)
    changes: dict[str, pl.Expr | pl.Series] = {
        TOTAL_SALES: total,
        "hours_sale": pl.Series(hiding.sales).arr.to_list(),
        "stock_hour6_22_cnt": pl.Series(flagged[:, COUNTED_HOURS].sum(axis=1)),
        "hours_stock_status": pl.Series(
            np.where(flagged, OUT_OF_STOCK, 1 - OUT_OF_STOCK)
        ).arr.to_list(),
    }
    return days.rows.with_columns(
        pl.when(touched).then(value).otherwise(pl.col(name)).cast(SALES_SCHEMA[name]).alias(name)
        for name, value in changes.items()
    )
