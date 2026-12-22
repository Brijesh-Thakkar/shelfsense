"""Does flag 1 mean out of stock? Compare sales at the same hour of day (DATA-3)."""

import polars as pl

from shelfsense_pipeline.profile.hours import is_out, sale
from shelfsense_pipeline.schema import HOURS_PER_DAY


def hourly_flag_table(rows: pl.LazyFrame) -> pl.DataFrame:
    """Row counts and mean hourly sales, out of stock and in stock, for every hour from 0 to 23."""
    hours = [
        pl.struct(
            hour=pl.lit(hour),
            out_rows=is_out(hour).sum(),
            in_rows=(~is_out(hour)).sum(),
            out_mean=sale(hour).filter(is_out(hour)).mean(),
            in_mean=sale(hour).filter(~is_out(hour)).mean(),
        )
        for hour in range(HOURS_PER_DAY)
    ]
    # One pass over the rows gives one list of 24 records, which then becomes 24 lines.
    found = rows.select(hours=pl.concat_list(hours)).collect(engine="streaming")
    return found.explode("hours").unnest("hours")


def has_enough_rows(min_rows: int) -> pl.Expr:
    return pl.min_horizontal("out_rows", "in_rows") >= min_rows


def flag_means_out_of_stock(table: pl.DataFrame, min_rows: int) -> bool:
    """Flagged hours sell less in every hour with enough rows, and there is such an hour."""
    judged = table.filter(has_enough_rows(min_rows))
    return judged.height > 0 and bool((judged["out_mean"] < judged["in_mean"]).all())
