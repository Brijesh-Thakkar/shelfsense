"""REC-1 holds for any method, because it is applied after all of them."""

from collections.abc import Callable
from datetime import date

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.method import (
    RECOVERED,
    Estimate,
    Evidence,
    respect_sales,
    to_table,
)

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]


@pytest.fixture(scope="session")
def evidence(day: DayMaker, table: TableMaker) -> Evidence:
    """Three days that each sold 2: seen in full, half seen, and not seen."""
    rows = table(*(day({9: 2}, dt=f"2024-03-{number}") for number in (28, 29, 30)))
    return Evidence(
        read_history(rows, date(2024, 3, 30)),
        shares=np.full((1, 24), 1 / 24),
        group=np.zeros(3, dtype=np.int64),
        observed_sales=np.array([2.0, 2.0, 0.0]),
        observed_share=np.array([1.0, 0.5, 0.0]),
    )


def test_the_table_has_one_row_per_day_and_every_column(evidence: Evidence) -> None:
    basis = pl.Series(["a", "b", "c"])
    recovered = to_table(evidence, Estimate(np.array([2.0, 4.0, 5.0]), basis))

    assert recovered.schema == RECOVERED
    assert recovered["recovered"].to_list() == [2, 4, 5]
    assert recovered["basis"].to_list() == ["a", "b", "c"]
    assert recovered.select("lower", "upper", "draws").null_count().row(0) == (3, 3, 3)


def test_a_method_cannot_break_rec_1(evidence: Evidence) -> None:
    """Too high on the full day, and too low on the others: both are put right."""
    wrong = np.array([9.0, 1.0, 1.0])
    estimate = Estimate(wrong, pl.Series(["x"] * 3), wrong, wrong + 3, np.stack([wrong] * 2, 1))

    recovered = to_table(evidence, estimate)

    assert recovered["recovered"].to_list() == [2, 2, 2]
    assert recovered["lower"].to_list() == [2, 2, 2]
    assert recovered["upper"].to_list() == [2, 4, 4]
    assert recovered["draws"].to_list() == [[2, 2]] * 3


@given(values=st.lists(st.floats(-1e6, 1e6), min_size=3, max_size=3))
def test_no_estimate_ends_below_sales(evidence: Evidence, values: list[float]) -> None:
    kept = respect_sales(np.array(values), evidence)

    assert (kept >= evidence.actual_sales).all()
    assert kept[0] == evidence.actual_sales[0]


def test_an_estimate_that_is_not_a_number_is_refused(evidence: Evidence) -> None:
    with pytest.raises(ValueError, match="not a number"):
        respect_sales(np.array([1.0, np.nan, 1.0]), evidence)
