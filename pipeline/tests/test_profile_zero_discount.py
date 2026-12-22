"""The rows with discount 0, on tables whose answer is worked out by hand."""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.profile import zero_discount as zero
from shelfsense_pipeline.profile.report import zero_discount_section
from shelfsense_pipeline.profile.settings import load_profile_settings

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

CONFIG = Path(__file__).parents[2] / "config" / "profile.yaml"
DAYS = [f"2024-03-{day}" for day in range(26, 32)]


def test_the_extent_counts_each_thing_once(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day({8: 2}, discount=0),
        day({8: 1}, discount=0, dt=DAYS[1]),
        day({8: 3}, discount=0, store_id=2),
        day({8: 6}, product_id=2, first_category_id=5),
    )

    assert zero.zero_extent(rows) == {
        "rows": 3,
        "series": 2,
        "products": 1,
        "stores": 2,
        "categories": 1,
        "share_of_rows": 3 / 4,
        "share_of_sales": 6 / 12,
    }


def test_discount_0_days_are_compared_with_the_same_series(
    day: DayMaker, table: TableMaker
) -> None:
    rows = table(
        # Product 1 has both kinds of day. Its day with a stockout is left out.
        day({8: 10}, discount=0),
        day({8: 20}, discount=0, dt=DAYS[1]),
        day({8: 99}, discount=0, dt=DAYS[2], out=[10]),
        day({8: 5}, dt=DAYS[3]),
        # Product 2 has only discount 0, so nothing can be compared.
        day({8: 60}, discount=0, product_id=2),
        # Product 3 never has it. Product 4 had it only on a day with a stockout.
        day({8: 1}, product_id=3),
        day({8: 7}, product_id=4),
        day({8: 7}, product_id=4, dt=DAYS[1], discount=0, out=[10]),
    )

    assert zero.zero_sales_levels(rows).rows() == [
        ("discount 0, all series", 3, 2, 30.0, 20.0, pytest.approx(52)),
        ("discount 0, series with both kinds of day", 2, 1, 15.0, 15.0, pytest.approx(19)),
        ("other days of those same series", 1, 1, 5.0, 5.0, 5.0),
        ("series that never have discount 0", 1, 1, 1.0, 1.0, 1.0),
    ]
    assert zero.zero_sales_ratio(rows) == 3


def test_a_run_ends_when_a_day_is_missed(day: DayMaker, table: TableMaker) -> None:
    # Product 1: days 0, 1 and 2, then day 4. Product 2: day 5. The order is mixed on purpose.
    rows = table(
        *(day(discount=0, dt=DAYS[index]) for index in (4, 2, 0, 1)),
        day(dt=DAYS[3]),
        day(discount=0, dt=DAYS[5], product_id=2),
    )

    runs = zero.zero_runs(rows)

    assert runs.select("product_id", "first", "days").rows() == [
        (1, date(2024, 3, 26), 3),
        (1, date(2024, 3, 30), 1),
        (2, date(2024, 3, 31), 1),
    ]
    assert zero.summarise_runs(runs, DAYS) == {
        "runs": 3,
        "one_day": pytest.approx(2 / 3),
        "mean": pytest.approx(5 / 3),
        "median": 1.0,
        "p90": pytest.approx(2.6),
        "longest": 3,
        "at_an_edge": 2,
        "whole_period": 0,
    }


def test_the_spread_is_over_the_stores_that_sell_the_product(
    day: DayMaker, table: TableMaker
) -> None:
    rows = table(
        # Product 1 shows 0 in one of four stores, then in both of the two that have a row.
        day(discount=0),
        *(day(store_id=store) for store in (2, 3, 4)),
        *(day(discount=0, store_id=store, dt=DAYS[0]) for store in (1, 2)),
        # Product 2 is sold in one store. Product 3 never shows 0.
        day(discount=0, product_id=2),
        day(product_id=3),
    )

    spread = zero.zero_spread(rows)

    assert spread.select("product_id", "stores", "share").rows() == [
        (1, 2, 1.0),
        (1, 4, 0.25),
        (2, 1, 1.0),
    ]
    assert zero.summarise_spread(spread, widespread=0.5) == {
        "product_days": 3,
        "in_one_store_only": 1,
        "mean": 0.625,
        "median": 0.625,
        "one_store_shows_zero": 0.5,
        "widespread": 0.5,
        "every_store": 0.5,
    }


def test_flags_are_shown_beside_all_other_rows(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day(discount=0, activity_flag=0, out=range(6, 14)),
        day(discount=0, out=[23]),
        day(activity_flag=0),
        day(activity_flag=0, discount=1.2),
    )

    assert zero.zero_flags(rows).rows() == [(True, 0.5, 0.5, 0.25), (False, 0.0, 0.0, 0.0)]


def test_the_section_shows_the_measures_and_refuses_to_call_them_planned(
    day: DayMaker, table: TableMaker
) -> None:
    rows = table(
        day({8: 3}, discount=0),
        day({8: 1}, dt=DAYS[1]),
        day({8: 6}, product_id=2, store_id=2, dt=DAYS[1]),
    )
    found = zero.measure_zero_discount(rows, DAYS, widespread=0.5)

    text = "\n".join(zero_discount_section(found, load_profile_settings(CONFIG)))

    assert "| Share of all sales | 30.00% |" in text
    assert "| discount 0, series with both kinds of day | 1 | 1 | 3.00 | 3.00 | 3.00 |" in text
    assert "is 3.0 times the mean on its other days" in text
    assert "does not support treating discount 0 as known in advance" in text
