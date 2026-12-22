"""A printed look at the dataset, to see that it is realistic. Never report these numbers."""

import polars as pl

from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY, OUT_OF_STOCK
from shelfsense_pipeline.synthetic.generate import Dataset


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


def example_day(dataset: Dataset) -> pl.DataFrame:
    """The training day that lost the most demand, of those that open in stock and close without."""
    status = pl.col("hours_stock_status").list
    opens_in_stock = status.first() != OUT_OF_STOCK
    closes_without = status.last() == OUT_OF_STOCK
    keys = ["store_id", "product_id", "dt"]
    return (
        dataset.train.filter(opens_in_stock, closes_without)
        .join(dataset.true_demand, on=keys)
        .sort(pl.col("demand_amount") - pl.col("sale_amount"), descending=True)
        .head(1)
        .select(
            *keys,
            pl.lit(list(range(HOURS_PER_DAY))).alias("hour"),
            pl.col("hours_demand").alias("true_demand"),
            pl.col("hours_sale").alias("sale"),
            pl.col("hours_stock_status").alias("out_of_stock"),
        )
        .explode("hour", "true_demand", "sale", "out_of_stock")
    )
