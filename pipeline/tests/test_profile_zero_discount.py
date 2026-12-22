"""The rows with discount 0, on tables whose answer is worked out by hand."""

from collections.abc import Callable

import polars as pl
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
