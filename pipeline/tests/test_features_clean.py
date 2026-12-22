"""The cleaning step fixes the discount and one name, and leaves everything else alone."""

from collections.abc import Callable

import polars as pl
from polars.testing import assert_frame_equal
from shelfsense_pipeline.features.clean import clean
from shelfsense_pipeline.synthetic.generate import Dataset

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]


def test_invalid_discounts_are_fixed(day: DayMaker, table: TableMaker) -> None:
    rows = table(*(day(discount=value) for value in (0.0, 0.4, 1.0, 1.2)))

    found = clean(rows).collect()

    assert found["discount"].to_list() == [None, 0.4, 1.0, 1.0]
    assert found["discount_was_zero"].to_list() == [True, False, False, False]


def test_the_holiday_flag_gets_an_honest_name(day: DayMaker, table: TableMaker) -> None:
    found = clean(table(day(holiday_flag=1), day(holiday_flag=0))).collect()

    assert found["non_working_day"].to_list() == [1, 0]
    assert "holiday_flag" not in found.columns


def test_every_other_column_is_unchanged(tiny: Dataset) -> None:
    others = pl.exclude("discount", "discount_was_zero", "holiday_flag", "non_working_day")

    found = clean(tiny.train.lazy()).select(others).collect()

    assert {"sale_amount", "hours_sale", "stock_hour6_22_cnt", "hours_stock_status"} <= set(
        found.columns
    )
    assert_frame_equal(found, tiny.train.select(others))
