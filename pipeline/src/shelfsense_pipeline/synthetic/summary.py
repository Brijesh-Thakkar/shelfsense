"""A printed look at the dataset, to see that it is realistic. Never report these numbers."""

import polars as pl

from shelfsense_pipeline.schema import COUNTED_HOURS, OUT_OF_STOCK


def summarise(sales: pl.DataFrame) -> dict[str, float]:
    """Row count and stockout shares. Every share looks at hours 6 to 21 only."""
    counted = COUNTED_HOURS.stop - COUNTED_HOURS.start
    count = pl.col("stock_hour6_22_cnt")
    hours_of_day = pl.col("hours_sale", "hours_stock_status").list.slice(
        COUNTED_HOURS.start, counted
    )
    closing_status = pl.col("hours_stock_status").list.get(COUNTED_HOURS.stop - 1)
    sold = pl.col("hours_sale") > 0
    flagged = pl.col("hours_stock_status") == OUT_OF_STOCK

    by_day = sales.select(
        rows=pl.len(),
        hours_out_of_stock=count.mean() / counted,
        days_with_a_stockout=(count > 0).mean(),
        days_out_all_day=(count == counted).mean(),
        partly_out_days_still_out_at_closing=(closing_status == OUT_OF_STOCK)
        .filter(count.is_between(1, counted - 1))
        .mean(),
    )
    by_hour = (
        sales.select(hours_of_day)
        .explode("hours_sale", "hours_stock_status")
        .select(
            flagged_hours_with_a_sale=sold.filter(flagged).mean(),
            other_hours_with_a_sale=sold.filter(~flagged).mean(),
        )
    )
    return by_day.row(0, named=True) | by_hour.row(0, named=True)
