"""A closer look at the rows with discount 0, which is not a possible price. A report only."""

from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.validate import SERIES

SALES: Final[pl.Expr] = pl.col("sale_amount")
IS_ZERO: Final[pl.Expr] = pl.col("discount").eq(0)
FLAGGED_HOURS: Final[pl.Expr] = pl.col("stock_hour6_22_cnt")


def zero_extent(rows: pl.LazyFrame) -> dict[str, float]:
    """What the rows with discount 0 touch, and their share of all rows and all sales."""
    found = rows.select(
        rows=IS_ZERO.sum(),
        series=pl.struct(SERIES).filter(IS_ZERO).n_unique(),
        products=pl.col("product_id").filter(IS_ZERO).n_unique(),
        stores=pl.col("store_id").filter(IS_ZERO).n_unique(),
        categories=pl.col("first_category_id").filter(IS_ZERO).n_unique(),
        share_of_rows=IS_ZERO.mean(),
        share_of_sales=SALES.filter(IS_ZERO).sum() / SALES.sum(),
    )
    return found.collect(engine="streaming").row(0, named=True)
