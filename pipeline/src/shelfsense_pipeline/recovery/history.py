"""The rows a recovery run may see. `read_history` is the only place where they are cut."""

from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np
import polars as pl
from numpy.typing import NDArray

from shelfsense_pipeline.features.clean import clean
from shelfsense_pipeline.features.panel import KEY, compact
from shelfsense_pipeline.schema import HOURS_PER_DAY, OUT_OF_STOCK

type Floats = NDArray[np.floating[Any]]
type Ints = NDArray[np.int64]
type Bools = NDArray[np.bool_]

HOURLY: Final = ("hours_sale", "hours_stock_status")
TOTAL_SALES: Final = "sale_amount"


@dataclass(frozen=True, slots=True)
class History:
    """One line per series and day, sorted by series and then by day.

    `days` holds the cleaned columns without the hourly ones. `sales` and `flagged` have the same
    lines, and one column per hour.
    """

    days: pl.DataFrame
    sales: Floats
    flagged: Bools


def read_history(rows: pl.LazyFrame, cutoff: date) -> History:
    """Raw rows up to and including `cutoff`. Nothing later is kept, so no method can use it."""

    def hours(name: str, dtype: type[pl.DataType]) -> pl.Expr:
        return pl.col(name).list.to_array(HOURS_PER_DAY).cast(pl.Array(dtype, HOURS_PER_DAY))

    known = rows.filter(pl.col("dt") <= cutoff.isoformat())
    others = [
        compact(name, dtype)
        for name, dtype in known.collect_schema().items()
        # Daily sales keep all their digits, so that an untouched day stays exactly the same.
        if name not in {*HOURLY, TOTAL_SALES, "dt"}
    ]
    table = (
        clean(
            known.select(
                *others,
                pl.col("dt").str.to_date(),
                TOTAL_SALES,
                hours("hours_sale", pl.Float32),
                hours("hours_stock_status", pl.Int8),
            )
        )
        .sort(KEY)
        .collect(engine="streaming")
    )
    if table.is_empty() or table["dt"].max() != cutoff:
        raise ValueError(f"the data has no rows on the cutoff, {cutoff}")
    if table.select(pl.struct(KEY).n_unique()).item() != table.height:
        raise ValueError("a series has the same day twice")
    return History(
        days=table.drop(HOURLY),
        sales=table["hours_sale"].to_numpy(),
        flagged=table["hours_stock_status"].to_numpy() == OUT_OF_STOCK,
    )
