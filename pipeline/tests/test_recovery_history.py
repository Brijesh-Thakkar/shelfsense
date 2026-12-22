"""The history is cut at the cutoff once, and keeps everything else."""

from collections.abc import Callable
from datetime import date

import polars as pl
import pytest
from shelfsense_pipeline.recovery.history import read_history

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

CUTOFF = date(2024, 3, 29)


def test_rows_after_the_cutoff_are_gone(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day({9: 3}, dt="2024-03-30"),
        day({9: 2}, out=[10], dt="2024-03-29"),
        day({9: 1}, dt="2024-03-28"),
    )

    history = read_history(rows, CUTOFF)

    assert history.days["dt"].to_list() == [date(2024, 3, 28), CUTOFF]
    assert history.sales[:, 9].tolist() == [1, 2]
    assert history.flagged[1].nonzero()[0].tolist() == [10]
    assert history.sales.shape == history.flagged.shape == (2, 24)


def test_rows_are_cleaned_and_sorted_by_series_then_day(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day(dt="2024-03-29", product_id=2, discount=0.0),
        day(dt="2024-03-29", product_id=1, discount=1.2),
        day(dt="2024-03-28", product_id=2, holiday_flag=0),
    )

    days = read_history(rows, CUTOFF).days

    assert days["product_id"].to_list() == [1, 2, 2]
    assert days["discount"].to_list() == [1, 1, None]
    assert days["non_working_day"].to_list() == [1, 0, 1]


def test_daily_sales_keep_every_digit(day: DayMaker, table: TableMaker) -> None:
    rows = table(day({9: 0.1}, dt="2024-03-29", sale_amount=0.1))

    assert read_history(rows, CUTOFF).days["sale_amount"].to_list() == [0.1]


def test_a_cutoff_without_data_is_refused(day: DayMaker, table: TableMaker) -> None:
    with pytest.raises(ValueError, match="no rows on the cutoff, 2024-03-29"):
        read_history(table(day()), CUTOFF)
    with pytest.raises(ValueError, match="no rows on the cutoff"):
        read_history(table(day(dt="2024-04-01")), CUTOFF)


def test_a_repeated_day_is_refused(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(dt="2024-03-29"), day(dt="2024-03-29"))

    with pytest.raises(ValueError, match="same day twice"):
        read_history(rows, CUTOFF)
