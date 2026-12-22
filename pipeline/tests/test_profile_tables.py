"""Each table of the profile, on rows whose answer is worked out by hand."""

from collections.abc import Callable

import polars as pl
import pytest
from shelfsense_pipeline.profile import tables
from shelfsense_pipeline.profile.tiers import TierCuts, series_levels

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

DAYS = ["2024-03-28", "2024-03-29", "2024-03-30"]
ALL_DAY = range(6, 22)
TOLERANCE = 1e-6


def test_hours_outside_six_to_twenty_one(day: DayMaker, table: TableMaker) -> None:
    # Sales: 2 of 8 are outside. Flags: 3 of 4 are outside, among 2 x 8 hours.
    rows = table(day({5: 1, 6: 3, 21: 3, 22: 1}, out=[0, 21, 22, 23]), day())

    assert tables.outside_stock_hours(rows) == {
        "share_of_sales": 2 / 8,
        "share_of_flagged_hours": 3 / 4,
        "flagged_share_of_these_hours": 3 / 16,
    }


def test_the_stockout_rate_of_an_hour() -> None:
    flags = pl.DataFrame({"hour": [6, 7], "out_rows": [1, 0], "in_rows": [3, 4]})

    assert tables.stockouts_by_hour(flags).rows() == [(6, 0.25), (7, 0.0)]


def test_stockout_rates_are_split_by_city(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day(city_id=2), day(city_id=1, out=ALL_DAY), day(city_id=1, out=[10, 23]), day(city_id=1)
    )

    assert tables.stockouts_by(rows, "city_id").rows() == [
        (1, 3, pytest.approx(17 / 48), pytest.approx(2 / 3), pytest.approx(1 / 3)),
        (2, 1, 0.0, 0.0, 0.0),
    ]


def test_stock_states_show_zero_sales_and_the_mean(day: DayMaker, table: TableMaker) -> None:
    rows = table(day({8: 3}), day(), day({8: 1}, out=[10]), day(out=ALL_DAY))

    assert tables.stock_states(rows).rows() == [
        ("in stock all day", 0.5, 0.5, 1.5),
        ("out part of the day", 0.25, 0.0, 1.0),
        ("out all day", 0.25, 1.0, 0.0),
        ("all days", 1.0, 0.5, 1.0),
    ]


def test_series_ever_out_all_day(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day(), day(out=ALL_DAY, dt=DAYS[1]), day(product_id=2, out=[10]), day(product_id=3)
    )

    assert tables.series_ever_out_all_day(rows) == pytest.approx(1 / 3)


def test_sales_steps_and_the_smallest_sales(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day({8: 1, 9: 0.5}), day({2: 0.04}), day({8: 2}))

    found = tables.sales_steps(rows, [1, 0.1, 0.01], TOLERANCE)

    assert found["daily"].to_list() == [pytest.approx(1 / 3), pytest.approx(2 / 3), 1.0]
    assert found["hourly"].to_list() == [2 / 4, 3 / 4, 1.0]
    assert tables.smallest_sales(rows) == {"daily": 0.04, "hourly": 0.04}


def test_the_tier_table_uses_only_the_tier_days(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day({8: 1}),
        day(dt=DAYS[1], out=ALL_DAY),
        day({8: 5}, product_id=2),
        day({8: 3}, product_id=3, out=[10]),
        # Outside the tier days, so it must change nothing.
        day(dt=DAYS[2], out=ALL_DAY),
    )
    levels = series_levels(rows, DAYS[:2], decimals=6)

    found = tables.tier_table(rows, levels, TierCuts(1, 2, low_max=1, medium_max=3), DAYS[:2])

    assert found.columns == [
        "tier", "series", "mean_level", "used_all_days", "hours_out", "zero_sales",
    ]  # fmt: skip
    assert found.rows() == [
        ("low", 1, 1.0, 0, 0.5, 0.5),
        ("medium", 1, 3.0, 1, 1 / 16, 0.0),
        ("high", 1, 5.0, 0, 0.0, 0.0),
    ]


def test_price_bands_separate_invalid_and_full_prices(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day({8: 1}, discount=0),
        day({8: 2}, discount=0.5, activity_flag=0),
        day({8: 4}, discount=0.5),
        day({8: 9}, discount=0.5, out=ALL_DAY),
        day({8: 3}, discount=0.51),
        day({8: 5}, discount=1),
        day({8: 6}, discount=1.2),
        day({8: 7}, discount=1),
    )

    found = tables.price_bands(rows, [0.5, 0.8])

    assert found.select("discount", "rows", "in_stock_sales").rows() == [
        ("0 (invalid)", 1, 1.0),
        ("above 0, up to 0.5", 3, 3.0),
        ("above 0.5, up to 0.8", 1, 3.0),
        ("above 0.8, below 1", 0, None),
        ("1 (full price)", 2, 6.0),
        ("above 1 (invalid)", 1, 6.0),
    ]
    assert found.row(1, named=True)["activity"] == pytest.approx(2 / 3)
    assert found.row(1, named=True)["hours_out"] == pytest.approx(1 / 3)
    assert found["share"].sum() == 1


def test_price_off_habits(day: DayMaker, table: TableMaker) -> None:
    # Product 1 is cut on days 1 and 2 of 3, product 2 always, and product 3 never. Product 2 comes
    # in the wrong order on purpose. Of the 4 cut days with a next day, 3 are followed by another.
    prices = {1: [0.8, 0.9, 1], 2: [0.5, 0.5, 0.5], 3: [1, 0, 1.2]}
    made = [
        day(product_id=product, dt=dt, discount=discount)
        for product, discounts in prices.items()
        for dt, discount in zip(DAYS, discounts, strict=True)
    ]

    assert tables.price_off_habits(table(*reversed(made))) == {
        "days_with_a_price_cut": pytest.approx(5 / 9),
        "series_never_cut": pytest.approx(1 / 3),
        "series_always_cut": pytest.approx(1 / 3),
        "still_cut_the_next_day": 3 / 4,
    }
