"""The hourly pattern comes from in-stock days, and small groups lean on their parents."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shelfsense_pipeline.recovery.groups import make_groups
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.pattern import Pattern, lean, learn_pattern
from shelfsense_pipeline.recovery.settings import MinimumRows, load_recovery_settings

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

REAL = load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml")
SETTINGS = replace(REAL, pattern_lean_days=10, minimum_rows=MinimumRows(1, 1, 1))


def learn(rows: pl.LazyFrame) -> Pattern:
    history = read_history(rows, date(2024, 3, 28))
    return learn_pattern(history, make_groups(history, SETTINGS.store_clusters), SETTINGS)


def test_only_in_stock_days_with_sales_count(day: DayMaker, table: TableMaker) -> None:
    pattern = learn(
        table(
            day({9: 1, 18: 1}, product_id=1),
            # A night flag does not matter, but one in hours 6 to 21 does.
            day({9: 1, 18: 3}, product_id=2, out=[0, 22]),
            day({9: 5}, product_id=3, out=[21]),
            day(product_id=4),
        )
    )

    assert pattern.days.sum() == 2
    assert pattern.by_group[0, [9, 18]] == pytest.approx([0.375, 0.625])


def test_a_big_seller_counts_as_much_as_a_small_one(day: DayMaker, table: TableMaker) -> None:
    pattern = learn(table(day({9: 100}, product_id=1), day({18: 1}, product_id=2)))

    assert pattern.by_group[0, [9, 18]] == pytest.approx([0.5, 0.5])


def test_working_and_non_working_days_differ(day: DayMaker, table: TableMaker) -> None:
    pattern = learn(
        table(
            *(day({9: 1}, product_id=product, holiday_flag=0) for product in range(40)),
            *(day({18: 1}, product_id=product, holiday_flag=1) for product in range(40, 80)),
        )
    )

    # Each kind has 40 days of its own and leans on the half-and-half category with 10.
    assert pattern.by_day_type[0, :, 9] == pytest.approx([0.9, 0.1])


def test_a_group_with_one_day_leans_on_its_parent(day: DayMaker, table: TableMaker) -> None:
    """Category 2 has one day, at hour 18. The 99 days of category 1 are all at hour 9."""
    pattern = learn(
        table(
            *(day({9: 1}, product_id=product, first_category_id=1) for product in range(99)),
            day({18: 1}, product_id=99, first_category_id=2),
        )
    )

    # Worked by hand: 1 day against 10 that look like the parent, at each of the three levels.
    overall = 0.01
    category = (1 + 10 * overall) / 11
    day_type = (1 + 10 * category) / 11
    group = (1 + 10 * day_type) / 11
    line = 1 * 2 * 3 + 1 * 3 + 0
    assert pattern.days.ravel()[line] == 1
    assert pattern.by_group[line, 18] == pytest.approx(group)
    assert group < 0.3, "one day alone would say 1.0"


def test_a_group_with_no_day_copies_its_parent(day: DayMaker, table: TableMaker) -> None:
    pattern = learn(table(day({9: 1}), day({18: 1}, product_id=2, first_category_id=2, out=[12])))

    assert pattern.by_group[2 * 3 + 3, 9] == pytest.approx(1)


def test_a_group_with_many_days_keeps_its_own_pattern() -> None:
    own, parent = np.array([0.2, 0.8]), np.array([0.8, 0.2])

    assert lean(own * 1e6, np.array(1e6), parent, 10) == pytest.approx(own, abs=1e-4)


@given(
    days=st.lists(
        st.tuples(
            st.lists(st.integers(0, 50), min_size=24, max_size=24),
            st.integers(1, 3),
            st.integers(0, 1),
            st.integers(1, 4),
        ),
        min_size=1,
        max_size=12,
    )
)
def test_shares_are_never_negative_and_add_up_to_1(
    day: DayMaker, table: TableMaker, days: list[tuple[list[int], int, int, int]]
) -> None:
    rows = [
        day(
            dict(enumerate(hours)),
            product_id=number,
            first_category_id=category,
            holiday_flag=non_working,
            store_id=store,
        )
        for number, (hours, category, non_working, store) in enumerate(days)
    ]
    pattern = learn(table(*rows, day({9: 1}, product_id=99)))

    for shares in (pattern.by_group, pattern.by_day_type):
        assert (shares >= 0).all()
        assert shares.sum(axis=-1) == pytest.approx(1)


def test_too_few_in_stock_days_is_an_error(day: DayMaker, table: TableMaker) -> None:
    history = read_history(table(day({9: 1})), date(2024, 3, 28))

    with pytest.raises(ValueError, match=r"only 1 fully in-stock days with sales, .* needs 30"):
        learn_pattern(history, make_groups(history, 3), REAL)
