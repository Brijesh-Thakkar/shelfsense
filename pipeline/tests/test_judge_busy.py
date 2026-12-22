"""The busy-day checks, on days worked out by hand."""

from collections.abc import Callable
from datetime import date

import polars as pl
import pytest
from shelfsense_pipeline.judge.busy import (
    busy_days,
    recorded_sales_by_stock,
    true_sales_by_outcome,
)
from shelfsense_pipeline.judge.days import read_days

# Product 1 sells 10 on average and product 2 sells 1. Only their busy days ran out.
JUDGED = pl.DataFrame(
    {
        "store_id": [1] * 7,
        "product_id": [1, 1, 1, 2, 2, 2, 3],
        "truth": [5.0, 10, 15, 0.5, 1, 1.5, 0],
        "touched": [False, False, True, False, False, True, False],
    }
)


def test_busy_is_measured_against_the_series_itself() -> None:
    found = busy_days(JUDGED)

    # Product 3 never sells, so none of its days can be busy.
    assert found["days"].to_list() == [2, 2, 2]
    assert found["busy"].to_list() == pytest.approx([0.5, 1, 1.5])
    assert found["truth"].to_list() == pytest.approx([2.75, 5.5, 8.25])
    assert found["ran_out"].to_list() == [0, 0, 1]
    assert found["third"].to_list() == ["quietest third", "middle third", "busiest third"]


def test_true_sales_of_days_that_ran_out_and_of_the_others() -> None:
    found = true_sales_by_outcome(JUDGED)

    assert found["touched"].to_list() == [True, False]
    assert found["days"].to_list() == [2, 5]
    assert found["truth"].to_list() == pytest.approx([8.25, 3.3])
    assert found["busy"].to_list() == pytest.approx([1.5, 0.75])


def test_every_day_has_one_kind_of_stock(
    day: Callable[..., dict[str, object]], table: Callable[..., pl.LazyFrame]
) -> None:
    rows = table(
        day({8: 1}),
        day({8: 2}, out=[2], product_id=2),
        day({8: 3}, out=[12], product_id=3),
        day({8: 6}, out=[13], product_id=4),
        day(out=range(24), product_id=5),
    )

    found = recorded_sales_by_stock(read_days(rows, date(2024, 3, 28), date(2024, 3, 28)))

    assert found["days"].to_list() == [1, 1, 2, 1, 5]
    assert found["share"].to_list() == pytest.approx([0.2, 0.2, 0.4, 0.2, 1])
    assert found["sales"].to_list() == pytest.approx([1, 2, 4.5, 0, 2.4])
