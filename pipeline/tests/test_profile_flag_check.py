"""The flag check must accept the true meaning of the flag, and reject the reverse."""

from collections.abc import Callable

import polars as pl
import pytest
from shelfsense_pipeline.profile.flag_check import flag_means_out_of_stock, hourly_flag_table

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]


@pytest.fixture
def rows(day: DayMaker, table: TableMaker) -> pl.LazyFrame:
    """Every hour is flagged on two days, with little sold, and not flagged on two others."""
    return table(
        day({8: 1.0, 9: 2.0} | dict.fromkeys(range(10, 24), 1.0)),
        day(dict.fromkeys(range(24), 1.0)),
        day({8: 0.5}, out=range(24)),
        day(out=range(24)),
    )


def test_means_and_counts_are_split_by_flag_at_each_hour(rows: pl.LazyFrame) -> None:
    found = hourly_flag_table(rows)

    assert found["hour"].to_list() == list(range(24))
    assert found.row(8) == (8, 2, 2, 0.25, 1.0)
    assert found.row(9) == (9, 2, 2, 0.0, 1.5)


def test_the_flag_means_out_of_stock(rows: pl.LazyFrame) -> None:
    assert flag_means_out_of_stock(hourly_flag_table(rows), min_rows=2)


def test_one_hour_the_other_way_round_fails(rows: pl.LazyFrame) -> None:
    lower = pl.when(pl.col("hour") == 9).then(9.0).otherwise(pl.col("out_mean"))

    assert not flag_means_out_of_stock(
        hourly_flag_table(rows).with_columns(out_mean=lower), min_rows=2
    )


def test_an_hour_with_too_few_rows_is_not_judged(rows: pl.LazyFrame) -> None:
    found = hourly_flag_table(rows)
    odd = pl.col("hour") == 9
    few = found.with_columns(
        out_rows=pl.when(odd).then(1).otherwise(pl.col("out_rows")),
        out_mean=pl.when(odd).then(9.0).otherwise(pl.col("out_mean")),
    )

    assert flag_means_out_of_stock(few, min_rows=2)
    assert not flag_means_out_of_stock(found, min_rows=3), "with no hour to judge it must fail"
