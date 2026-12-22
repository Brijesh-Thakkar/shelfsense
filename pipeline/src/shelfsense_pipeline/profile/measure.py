"""Everything the data profile shows, measured in one go."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from shelfsense_pipeline.profile import tables
from shelfsense_pipeline.profile.check import CheckedFact
from shelfsense_pipeline.profile.comparison import (
    Difference,
    comparable_measures,
    largest_differences,
)
from shelfsense_pipeline.profile.flag_check import flag_means_out_of_stock, hourly_flag_table
from shelfsense_pipeline.profile.published import check_facts
from shelfsense_pipeline.profile.run_out import RunOut, measure_run_out
from shelfsense_pipeline.profile.settings import ProfileSettings
from shelfsense_pipeline.profile.tiers import TierCuts, find_cuts, series_levels
from shelfsense_pipeline.profile.zero_discount import ZeroDiscount, measure_zero_discount


@dataclass(frozen=True, slots=True)
class Profile:
    facts: Mapping[str, CheckedFact]
    flag_table: pl.DataFrame
    flag_check_passed: bool
    run_out: RunOut
    outside: Mapping[str, float]
    by_hour: pl.DataFrame
    by_city: pl.DataFrame
    by_category: pl.DataFrame
    states: pl.DataFrame
    series_ever_out_all_day: float
    steps: pl.DataFrame
    smallest: Mapping[str, float]
    cuts: TierCuts
    tiers: pl.DataFrame
    price_bands: pl.DataFrame
    price_habits: Mapping[str, float]
    zero_discount: ZeroDiscount
    differences: Sequence[Difference]

    @property
    def passed(self) -> bool:
        return self.flag_check_passed and all(fact.passed for fact in self.facts.values())


def measure_profile(
    rows: pl.LazyFrame,
    synthetic: pl.LazyFrame,
    days: Sequence[str],
    tolerance: float,
    settings: ProfileSettings,
    cuts: TierCuts,
) -> Profile:
    """Measure the training rows. `cuts` are the saved ones, and must still describe these rows."""
    span = settings.tier_days
    levels = series_levels(rows, span.of(days), settings.tier_level_decimals)
    if (found := find_cuts(levels, span.first, span.last)) != cuts:
        raise ValueError(f"the saved tier cut points are {cuts}, but the data gives {found}")
    run_out = measure_run_out(rows)
    flag_table = hourly_flag_table(rows)
    return Profile(
        facts=check_facts(rows, run_out, days, tolerance, settings),
        flag_table=flag_table,
        flag_check_passed=flag_means_out_of_stock(flag_table, settings.flag_check_min_rows),
        run_out=run_out,
        outside=tables.outside_stock_hours(rows),
        by_hour=tables.stockouts_by_hour(flag_table),
        by_city=tables.stockouts_by(rows, "city_id"),
        by_category=tables.stockouts_by(rows, "first_category_id"),
        states=tables.stock_states(rows),
        series_ever_out_all_day=tables.series_ever_out_all_day(rows),
        steps=tables.sales_steps(rows, settings.sales_steps, tolerance),
        smallest=tables.smallest_sales(rows),
        cuts=cuts,
        tiers=tables.tier_table(rows, levels, cuts, span.of(days)),
        price_bands=tables.price_bands(rows, settings.discount_bands),
        price_habits=tables.price_off_habits(rows),
        zero_discount=measure_zero_discount(rows, days, settings.widespread_share),
        differences=largest_differences(
            comparable_measures(rows, tolerance),
            comparable_measures(synthetic, tolerance),
            settings.largest_differences,
        ),
    )
