"""Turn the arrays into tables with one row per store, product and day."""

from datetime import date
from typing import Final

import polars as pl

from shelfsense_pipeline.schema import HOURS_PER_DAY
from shelfsense_pipeline.synthetic.config import QuantityConfig
from shelfsense_pipeline.synthetic.types import Ints

# The answers. They live in their own file, so no sales file can reveal them.
TRUE_DEMAND_SCHEMA: Final = pl.Schema(
    {
        "store_id": pl.Int64(),
        "product_id": pl.Int64(),
        "dt": pl.String(),
        "demand_amount": pl.Float64(),
        "hours_demand": pl.List(pl.Float64()),
    }
)


def list_rows(series: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    """Every series on every day, in the order of the arrays: series first, then day."""
    dates = pl.DataFrame({"dt": [day.isoformat() for day in days]})
    return series.join(dates, how="cross", maintain_order="left_right")


def hour_lists(name: str, values: Ints) -> pl.Series:
    """One list of 24 hourly values per row."""
    return pl.Series(name, values.reshape(-1, HOURS_PER_DAY)).arr.to_list()


def true_demand_table(rows: pl.DataFrame, demand: Ints, quantity: QuantityConfig) -> pl.DataFrame:
    """What customers wanted, in items."""
    return rows.with_columns(
        pl.Series("demand_amount", demand.sum(axis=2).ravel()) / quantity.units_per_item,
        hour_lists("hours_demand", demand).list.eval(pl.element() / quantity.units_per_item),
    ).select(pl.col(name).cast(dtype) for name, dtype in TRUE_DEMAND_SCHEMA.items())
