"""Turn the arrays into tables with one row per store, product and day."""

from collections.abc import Mapping
from datetime import date
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY, OUT_OF_STOCK, SALES_SCHEMA
from shelfsense_pipeline.synthetic.config import QuantityConfig
from shelfsense_pipeline.synthetic.types import Bools, Floats, Ints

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


def sales_table(
    rows: pl.DataFrame,
    sales: Ints,
    out_of_stock: Bools,
    daily: Mapping[str, Floats | Ints],
    quantity: QuantityConfig,
) -> pl.DataFrame:
    """What the dataset shows. `daily` holds the columns with one value per series and day."""
    status = np.where(out_of_stock, OUT_OF_STOCK, 1 - OUT_OF_STOCK)
    counted = out_of_stock[:, :, COUNTED_HOURS].sum(axis=2)
    return rows.with_columns(
        pl.Series("sale_amount", sales.sum(axis=2).ravel()) / quantity.units_per_item,
        hour_lists("hours_sale", sales).list.eval(pl.element() / quantity.units_per_item),
        pl.Series("stock_hour6_22_cnt", counted.ravel()),
        hour_lists("hours_stock_status", status),
        *(pl.Series(name, values.ravel()) for name, values in daily.items()),
    ).select(pl.col(name).cast(dtype) for name, dtype in SALES_SCHEMA.items())
