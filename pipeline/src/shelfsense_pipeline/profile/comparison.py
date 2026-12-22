"""Where the synthetic data differs most from the real data. A report only."""

from collections.abc import Mapping
from math import inf, log
from typing import NamedTuple

import polars as pl

from shelfsense_pipeline.profile import facts, tables
from shelfsense_pipeline.profile.published import TENTH
from shelfsense_pipeline.profile.run_out import measure_run_out
from shelfsense_pipeline.schema import OUT_OF_STOCK


class Difference(NamedTuple):
    label: str
    real: float
    synthetic: float

    @property
    def size(self) -> float:
        """How many times larger one is than the other, as a logarithm, so both ways count alike.

        Rounded, because float sums can differ in their last digits from run to run, and that must
        never change the order of two lines.
        """
        if self.real == self.synthetic:
            return 0
        if min(self.real, self.synthetic) <= 0:
            return inf
        return round(abs(log(self.synthetic / self.real)), 6)


def comparable_measures(rows: pl.LazyFrame, tolerance: float) -> dict[str, float]:
    """Shares and averages only. Counts depend on the size of the dataset, so they are left out."""
    outside = tables.outside_stock_hours(rows)
    habits = tables.price_off_habits(rows)
    states = {row["state"]: row for row in tables.stock_states(rows).to_dicts()}
    run_out = measure_run_out(rows)
    status = pl.col("hours_stock_status").list
    open_and_close = rows.select(
        opening=(status.get(6) == OUT_OF_STOCK).mean(),
        closing=(status.get(21) == OUT_OF_STOCK).mean(),
        activity=(pl.col("activity_flag") == 1).mean(),
        mean_sales=pl.col("sale_amount").mean(),
    )
    single = open_and_close.collect(engine="streaming").row(0, named=True)
    return {
        "Hours 6 to 21 out of stock": facts.hours_out_of_stock(rows),
        "Days with any stockout hour": facts.days_with_a_stockout(rows),
        "Days out of stock all day": facts.days_out_all_day(rows),
        "Partly stocked days still out at closing": facts.partly_out_days_out_at_closing(rows),
        "Out of stock at hour 6": single["opening"],
        "Out of stock at hour 21": single["closing"],
        "Night hours (0 to 5, 22, 23) flagged": outside["flagged_share_of_these_hours"],
        "Sales made at night": outside["share_of_sales"],
        "Flagged hours with a sale": facts.flagged_hours_with_a_sale(rows),
        "Unflagged hours with a sale": facts.unflagged_hours_with_a_sale(rows),
        "First flagged hour with a sale": run_out.first_flagged_hour_with_a_sale,
        "Hour before it with a sale": run_out.hour_before_with_a_sale,
        "Average daily sales": single["mean_sales"],
        "Zero-sales days, in stock all day": states["in stock all day"]["zero_sales"],
        "Zero-sales days, out part of the day": states["out part of the day"]["zero_sales"],
        "Zero-sales days, out all day": states["out all day"]["zero_sales"],
        "Daily sales above 0 in steps of 0.1": facts.daily_sales_in_steps(rows, TENTH, tolerance),
        "Days with a price cut": habits["days_with_a_price_cut"],
        "Series never cut in price": habits["series_never_cut"],
        "Series always cut in price": habits["series_always_cut"],
        "Price still cut the next day": habits["still_cut_the_next_day"],
        "Days with activity_flag 1": single["activity"],
    }


def largest_differences(
    real: Mapping[str, float], synthetic: Mapping[str, float], count: int
) -> list[Difference]:
    """Ranked by ratio, largest first."""
    found = [Difference(label, value, synthetic[label]) for label, value in real.items()]
    return sorted(found, key=lambda difference: difference.size, reverse=True)[:count]
