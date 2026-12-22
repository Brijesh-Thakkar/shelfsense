"""Columns of the FreshRetailNet-50K files, and what their values mean."""

from typing import Final

import polars as pl

# In `hours_stock_status`, 1 means OUT of stock. The dataset paper says the opposite, but the
# official code and the files themselves agree on this. See PRD section 3, trap 1.
OUT_OF_STOCK: Final = 1

HOURS_PER_DAY: Final = 24

# `stock_hour6_22_cnt` counts the out-of-stock hours in this half-open range: hours 6 to 21.
COUNTED_HOURS: Final = slice(6, 22)

# Every column of `train.parquet` and `eval.parquet`, in file order.
SALES_SCHEMA: Final = pl.Schema(
    {
        "city_id": pl.Int64(),
        "store_id": pl.Int64(),
        "management_group_id": pl.Int64(),
        "first_category_id": pl.Int64(),
        "second_category_id": pl.Int64(),
        "third_category_id": pl.Int64(),
        "product_id": pl.Int64(),
        "dt": pl.String(),
        "sale_amount": pl.Float64(),
        "hours_sale": pl.List(pl.Float64()),
        "stock_hour6_22_cnt": pl.Int32(),
        # The dataset page says int32, but the files at the pinned revision hold int64.
        "hours_stock_status": pl.List(pl.Int64()),
        "discount": pl.Float64(),
        "holiday_flag": pl.Int32(),
        "activity_flag": pl.Int32(),
        "precpt": pl.Float64(),
        "avg_temperature": pl.Float64(),
        "avg_humidity": pl.Float64(),
        "avg_wind_level": pl.Float64(),
    }
)
