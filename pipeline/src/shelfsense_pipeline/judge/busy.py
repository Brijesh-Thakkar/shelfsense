"""Do busy days run out more, in the pretend run-outs and in real life? (REC-5 and trap 3)"""

from typing import Final

import polars as pl

from shelfsense_pipeline.features.panel import SERIES
from shelfsense_pipeline.judge.days import Days
from shelfsense_pipeline.profile.hours import STOCK_HOURS

TRUTH: Final[pl.Expr] = pl.col("truth")
THIRDS: Final = ("quietest third", "middle third", "busiest third")


def busy_days(judged: pl.DataFrame) -> pl.DataFrame:
    """The share of days that ran out, by how busy the day was for its own series.

    `judged` holds the days that got a pretend stock, whether it ran out or not. How busy a day was
    is its true sales divided by the average of the series over these days. So a product that always
    sells a lot does not count as busy.
    """
    busy = TRUTH / TRUTH.mean().over(SERIES)
    ranked = judged.filter(TRUTH.mean().over(SERIES) > 0).with_columns(busy=busy)
    third = ((pl.col("busy").rank("ordinal") - 1) * len(THIRDS) // pl.len()).cast(pl.Int64)
    return (
        ranked.with_columns(third=third)
        .group_by("third")
        .agg(
            days=pl.len(),
            busy=pl.col("busy").mean(),
            truth=TRUTH.mean(),
            ran_out=pl.col("touched").mean(),
        )
        .sort("third")
        .with_columns(third=pl.col("third").replace_strict(dict(enumerate(THIRDS))))
    )


def true_sales_by_outcome(judged: pl.DataFrame) -> pl.DataFrame:
    """Average true sales of the days that ran out and of the others, as they are and per series.

    `busy` divides by the average of the series, as in `busy_days`.
    """
    average = TRUTH.mean().over(SERIES)
    return (
        judged.with_columns(busy=pl.when(average > 0).then(TRUTH / average))
        .group_by("touched")
        .agg(days=pl.len(), truth=TRUTH.mean(), busy=pl.col("busy").mean())
        .sort("touched", descending=True)
    )


def recorded_sales_by_stock(days: Days) -> pl.DataFrame:
    """Average recorded sales of all days by their real stock, to show how in-stock days lean.

    Days with a stockout sold at least this much, so their true demand is higher still.
    """
    counted = pl.col("stock_hour6_22_cnt")
    groups: dict[str, pl.Expr | pl.Series] = {
        "no flag in 24 hours (scored)": pl.Series(days.never_flagged),
        "flagged only at night": pl.Series(days.in_stock & ~days.never_flagged),
        "out part of hours 6 to 21": (counted > 0) & (counted < len(STOCK_HOURS)),
        "out in all hours 6 to 21": counted == len(STOCK_HOURS),
        "all days": pl.lit(True),
    }
    return pl.concat(
        days.rows.filter(group).select(
            stock=pl.lit(name),
            days=pl.len(),
            share=pl.len() / days.rows.height,
            sales=pl.col("sale_amount").mean(),
        )
        for name, group in groups.items()
    )
