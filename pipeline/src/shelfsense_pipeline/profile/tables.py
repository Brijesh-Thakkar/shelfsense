"""The tables of the data profile (DATA-5). Shares go from 0 to 1."""

from collections.abc import Sequence
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.validate import SERIES
from shelfsense_pipeline.profile.facts import daily_sales_in_steps, hourly_sales_in_steps
from shelfsense_pipeline.profile.hours import STOCK_HOURS, count_hours, is_out, sale
from shelfsense_pipeline.profile.tiers import TIERS, TierCuts, tier
from shelfsense_pipeline.schema import HOURS_PER_DAY

FLAGGED_HOURS: Final[pl.Expr] = pl.col("stock_hour6_22_cnt")
SALES: Final[pl.Expr] = pl.col("sale_amount")


def outside_stock_hours(rows: pl.LazyFrame) -> dict[str, float]:
    """How much happens in hours 0 to 5, 22 and 23, which the stock measures leave out."""
    everything = range(HOURS_PER_DAY)
    outside = [hour for hour in everything if hour not in STOCK_HOURS]

    def sold(hours: Sequence[int]) -> pl.Expr:
        return pl.sum_horizontal(sale(hour).sum() for hour in hours)

    flagged = count_hours(is_out, outside)
    found = rows.select(
        share_of_sales=sold(outside) / sold(everything),
        share_of_flagged_hours=flagged / count_hours(is_out, everything),
        flagged_share_of_these_hours=flagged / (pl.len() * len(outside)),
    )
    return found.collect(engine="streaming").row(0, named=True)


def stockouts_by_hour(flag_table: pl.DataFrame) -> pl.DataFrame:
    """Share of days flagged at each hour, from the counts of the flag check."""
    out, total = pl.col("out_rows"), pl.col("out_rows") + pl.col("in_rows")
    return flag_table.select("hour", out=out / total)


def stockouts_by(rows: pl.LazyFrame, column: str) -> pl.DataFrame:
    """Stockout rates in hours 6 to 21 for each value of the column."""
    return (
        rows.group_by(column)
        .agg(
            rows=pl.len(),
            hours_out=FLAGGED_HOURS.mean() / len(STOCK_HOURS),
            days_with_a_stockout=(FLAGGED_HOURS > 0).mean(),
            days_out_all_day=(FLAGGED_HOURS.eq(len(STOCK_HOURS))).mean(),
        )
        .sort(column)
        .collect(engine="streaming")
    )


def stock_states(rows: pl.LazyFrame) -> pl.DataFrame:
    """Days in stock from 6 to 21, partly out, out all day, and all of them together."""
    states = {
        "in stock all day": FLAGGED_HOURS.eq(0),
        "out part of the day": FLAGGED_HOURS.is_between(1, len(STOCK_HOURS) - 1),
        "out all day": FLAGGED_HOURS.eq(len(STOCK_HOURS)),
        "all days": pl.lit(True),
    }
    return pl.concat(
        [
            rows.select(total=pl.len(), state=pl.lit(name), member=member, sales=SALES)
            .filter("member")
            .select(
                state=pl.col("state").first(),
                share=pl.len() / pl.col("total").first(),
                zero_sales=(pl.col("sales") == 0).mean(),
                mean_sales=pl.col("sales").mean(),
            )
            for name, member in states.items()
        ]
    ).collect(engine="streaming")


def series_ever_out_all_day(rows: pl.LazyFrame) -> float:
    """Share of series with at least one full-day stockout."""
    ever = (FLAGGED_HOURS.eq(len(STOCK_HOURS))).any().alias("ever")
    series = rows.group_by(SERIES).agg(ever).select(pl.col("ever").mean())
    return float(series.collect(engine="streaming").item())


def sales_steps(rows: pl.LazyFrame, steps: Sequence[float], tolerance: float) -> pl.DataFrame:
    """Share of the sales above 0 that are whole multiples of each step."""
    return pl.DataFrame(
        {
            "step": [float(step) for step in steps],
            "daily": [daily_sales_in_steps(rows, step, tolerance) for step in steps],
            "hourly": [hourly_sales_in_steps(rows, step, tolerance) for step in steps],
        }
    )


def smallest_sales(rows: pl.LazyFrame) -> dict[str, float]:
    """The smallest daily and hourly sales above 0."""
    hourly = pl.min_horizontal(
        sale(hour).filter(sale(hour) > 0).min() for hour in range(HOURS_PER_DAY)
    )
    found = rows.select(daily=SALES.filter(SALES > 0).min(), hourly=hourly)
    return found.collect(engine="streaming").row(0, named=True)


def tier_table(
    rows: pl.LazyFrame, levels: pl.DataFrame, cuts: TierCuts, days: Sequence[str]
) -> pl.DataFrame:
    """Each tier on the days that define it. `levels` comes from `series_levels`."""
    tiers = levels.lazy().with_columns(tier=tier(cuts))
    by_series = tiers.group_by("tier").agg(
        series=pl.len(),
        mean_level=pl.col("level").mean(),
        used_all_days=pl.col("used_all_days").sum(),
    )
    by_day = (
        rows.filter(pl.col("dt").is_in(days))
        .join(tiers.select(*SERIES, "tier"), on=SERIES)
        .group_by("tier")
        .agg(
            hours_out=FLAGGED_HOURS.mean() / len(STOCK_HOURS),
            zero_sales=(SALES == 0).mean(),
        )
    )
    order = pl.LazyFrame({"tier": TIERS})
    return (
        order.join(by_series, on="tier", how="left", maintain_order="left")
        .join(by_day, on="tier", how="left", maintain_order="left")
        .collect(engine="streaming")
    )


def price_band(edges: Sequence[float]) -> pl.Expr:
    """The position of the band. A discount of 0.8 means that the customer pays 80%."""
    discount = pl.col("discount")
    inner = pl.sum_horizontal((discount > edge).cast(pl.Int64) for edge in edges)
    # 0 is invalid, then one band up to each edge and one below full price, full price, above 1.
    return (
        pl.when(discount == 0)
        .then(0)
        .when(discount > 1)
        .then(len(edges) + 3)
        .when(discount == 1)
        .then(len(edges) + 2)
        .otherwise(inner + 1)
    )


def band_names(edges: Sequence[float]) -> list[str]:
    limits = [0.0, *edges]
    inner = [f"above {low:g}, up to {high:g}" for low, high in zip(limits, edges, strict=False)]
    last = f"above {limits[-1]:g}, below 1"
    return ["0 (invalid)", *inner, last, "1 (full price)", "above 1 (invalid)"]


def price_bands(rows: pl.LazyFrame, edges: Sequence[float]) -> pl.DataFrame:
    names = band_names(edges)
    found = (
        rows.group_by(price_band(edges).cast(pl.Int64).alias("band"))
        .agg(
            rows=pl.len(),
            activity=(pl.col("activity_flag") == 1).mean(),
            hours_out=FLAGGED_HOURS.mean() / len(STOCK_HOURS),
            in_stock_sales=SALES.filter(FLAGGED_HOURS == 0).mean(),
        )
        .collect(engine="streaming")
    )
    order = pl.DataFrame({"discount": names}).with_columns(
        band=pl.int_range(pl.len(), dtype=pl.Int64)
    )
    return (
        order.join(found, on="band", how="left", maintain_order="left")
        .with_columns(pl.col("rows").fill_null(0))
        .with_columns(share=pl.col("rows") / pl.col("rows").sum())
        .drop("band")
    )


def price_off_habits(rows: pl.LazyFrame) -> dict[str, float]:
    """Price-off means a discount above 0 and below 1."""
    cut = pl.col("cut")
    days = rows.sort(*SERIES, "dt").select(
        *SERIES, cut=(pl.col("discount") > 0) & (pl.col("discount") < 1)
    )
    series = days.group_by(SERIES).agg(
        share=cut.mean(),
        pairs=cut.slice(0, pl.len() - 1).sum(),
        stays=(cut & cut.shift(-1)).sum(),
    )
    found = series.select(
        days_with_a_price_cut=pl.col("share").mean(),
        series_never_cut=(pl.col("share") == 0).mean(),
        series_always_cut=(pl.col("share") == 1).mean(),
        still_cut_the_next_day=pl.col("stays").sum() / pl.col("pairs").sum(),
    )
    return found.collect(engine="streaming").row(0, named=True)
