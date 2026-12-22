"""The rows with discount 0, on tables whose answer is worked out by hand."""

from collections.abc import Callable

import polars as pl
import pytest
from shelfsense_pipeline.profile import zero_discount as zero

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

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
