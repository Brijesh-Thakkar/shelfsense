"""Days are grouped by category, kind of day and store size, from known days only."""

from collections.abc import Callable
from datetime import date

import polars as pl
from shelfsense_pipeline.recovery.groups import make_groups, store_clusters
from shelfsense_pipeline.recovery.history import read_history

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

DAY = date(2024, 3, 28)


def test_stores_are_split_in_three_by_total_sales(day: DayMaker, table: TableMaker) -> None:
    """Store 1 sells the most in total, although no single product of it does."""
    sales = {1: [4, 5], 2: [1], 3: [8], 4: [2], 5: [7], 6: [3]}
    rows = table(
        *(
            day({9: amount}, store_id=store, product_id=product)
            for store, amounts in sales.items()
            for product, amount in enumerate(amounts)
        )
    )

    history = read_history(rows, DAY)
    cluster = store_clusters(history, 3).tolist()

    assert dict(zip(history.days["store_id"], cluster, strict=True)) == {
        2: 0,
        4: 0,
        6: 1,
        5: 1,
        3: 2,
        1: 2,
    }


def test_stores_with_equal_sales_share_a_cluster(day: DayMaker, table: TableMaker) -> None:
    rows = table(*(day({9: 1}, store_id=store) for store in range(5)))

    assert store_clusters(read_history(rows, DAY), 3).tolist() == [0] * 5


def test_later_sales_do_not_change_the_clusters(day: DayMaker, table: TableMaker) -> None:
    known = [day({9: store}, store_id=store) for store in (1, 2, 3)]
    later = day({9: 100}, store_id=1, dt="2024-03-29")

    assert store_clusters(read_history(table(*known, later), DAY), 3).tolist() == [0, 1, 2]


def test_a_group_is_a_category_a_kind_of_day_and_a_cluster(
    day: DayMaker, table: TableMaker
) -> None:
    rows = table(
        day({9: 1}, store_id=1, first_category_id=7, holiday_flag=0),
        day({9: 2}, store_id=2, first_category_id=7, holiday_flag=1),
        day({9: 3}, store_id=3, first_category_id=4, holiday_flag=1),
    )

    groups = make_groups(read_history(rows, DAY), 3)

    assert groups.categories.tolist() == [4, 7]
    assert groups.shape == (2, 2, 3)
    assert groups.of_day.tolist() == [6, 10, 5]
