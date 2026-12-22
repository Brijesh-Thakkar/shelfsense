"""Measure every published fact, with the definition that was used."""

from collections.abc import Sequence

import polars as pl

from shelfsense_pipeline.profile import facts
from shelfsense_pipeline.profile.check import CheckedFact
from shelfsense_pipeline.profile.run_out import RunOut
from shelfsense_pipeline.profile.settings import ProfileSettings

# The published step: 97.9% of sales are multiples of it.
TENTH = 0.1


def check_facts(
    rows: pl.LazyFrame,
    run_out: RunOut,
    days: Sequence[str],
    tolerance: float,
    settings: ProfileSettings,
) -> dict[str, CheckedFact]:
    """Every fact of `config/profile.yaml`, by its name there. An unknown or missing one fails."""
    weeks = [facts.in_stock_weeks(rows, fold.of(days)) for fold in settings.validation_folds]
    first, last = settings.first_week, settings.last_week
    measured: dict[str, tuple[str, dict[str, float]]] = {
        "missing_values": (
            "Missing values",
            {"cells that are null, NaN or infinite": facts.missing_values(rows)},
        ),
        "duplicate_rows": (
            "Duplicate rows",
            {"rows repeating a store, product and day": facts.duplicate_rows(rows, days)},
        ),
        "missing_days": (
            "Gaps in days",
            {"missing days, added over all series": facts.missing_days(rows, days)},
        ),
        "wrong_daily_totals": (
            "Days whose sales differ from the sum of hourly sales",
            {"rows, beyond float rounding": facts.wrong_daily_totals(rows, tolerance)},
        ),
        "hours_out_of_stock": (
            "Hours out of stock",
            {"flagged share of hours 6 to 21": facts.hours_out_of_stock(rows)},
        ),
        "days_with_a_stockout": (
            "Days with any stockout hour",
            {"at least 1 flagged hour from 6 to 21": facts.days_with_a_stockout(rows)},
        ),
        "days_out_all_day": (
            "Days out of stock all day",
            {"all 16 hours from 6 to 21 flagged": facts.days_out_all_day(rows)},
        ),
        "partly_out_days_out_at_closing": (
            "Partly stocked days still out of stock at closing",
            {
                "hour 21 flagged, of days with 1 to 15 flagged hours": (
                    facts.partly_out_days_out_at_closing(rows)
                )
            },
        ),
        "flagged_hours_with_a_sale": (
            "Flagged hours with a sale",
            {"hours 6 to 21": facts.flagged_hours_with_a_sale(rows)},
        ),
        "unflagged_hours_with_a_sale": (
            "Unflagged hours with a sale",
            {"hours 6 to 21": facts.unflagged_hours_with_a_sale(rows)},
        ),
        "products_per_store_mean": (
            "Products per store, average",
            {"different products": facts.products_per_store_mean(rows)},
        ),
        "products_per_store_min": (
            "Products per store, lowest",
            {"different products": facts.products_per_store_min(rows)},
        ),
        "products_per_store_max": (
            "Products per store, highest",
            {"different products": facts.products_per_store_max(rows)},
        ),
        "sales_in_tenths": (
            "Sales that are multiples of 0.1",
            {
                "daily sales above 0": facts.daily_sales_in_steps(rows, TENTH, tolerance),
                "hourly sales above 0": facts.hourly_sales_in_steps(rows, TENTH, tolerance),
                "daily sales, zero-sales days included": (
                    facts.daily_sales_with_zeros_in_steps(rows, TENTH, tolerance)
                ),
            },
        ),
        "in_stock_weeks_lowest_fold": (
            "Series-weeks with no stockout, lowest fold",
            {"no flagged hour from 6 to 21 on all 7 days": min(weeks)},
        ),
        "in_stock_weeks_highest_fold": (
            "Series-weeks with no stockout, highest fold",
            {"no flagged hour from 6 to 21 on all 7 days": max(weeks)},
        ),
        "first_week_daily_sales": (
            "Average daily sales, first week",
            {
                f"days {first.first} to {first.last}": (
                    facts.average_daily_sales(rows, first.of(days))
                )
            },
        ),
        "last_week_daily_sales": (
            "Average daily sales, last week",
            {f"days {last.first} to {last.last}": facts.average_daily_sales(rows, last.of(days))},
        ),
        "non_working_days": (
            "holiday_flag is 1",
            {"share of rows": facts.non_working_days(rows)},
        ),
        "zero_discounts": (
            "Discounts equal to 0",
            {"share of rows": facts.zero_discounts(rows)},
        ),
        "discounts_above_one": (
            "Discounts above 1",
            {"number of rows": facts.discounts_above_one(rows)},
        ),
        "first_flagged_hour_with_a_sale": (
            "First flagged hour with a sale",
            {"run-out days, defined below": run_out.first_flagged_hour_with_a_sale},
        ),
        "hour_before_with_a_sale": (
            "Hour before it with a sale",
            {"run-out days, defined below": run_out.hour_before_with_a_sale},
        ),
    }
    if different := measured.keys() ^ settings.published.keys():
        raise ValueError(f"published facts without a match: {', '.join(sorted(different))}")
    return {
        name: CheckedFact(label, settings.published[name], readings)
        for name, (label, readings) in measured.items()
    }
