"""R1 divides by P, and uses earlier days when it cannot."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.method import Evidence, to_table
from shelfsense_pipeline.recovery.raw_sales import ACTUAL_SALES
from shelfsense_pipeline.recovery.scaling import (
    CATEGORY_MEDIAN,
    OBSERVED,
    SCALED,
    SERIES_AVERAGE,
    scale_up,
)
from shelfsense_pipeline.recovery.settings import MinimumRows, load_recovery_settings

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]
# Total sales, S and P of one day.
type Day = tuple[float, float, float]
type Run = Callable[..., tuple[list[float], list[str]]]

SETTINGS = replace(
    load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml"),
    smallest_share_to_scale=0.1,
    minimum_rows=MinimumRows(pattern=1, series_average=1, category_median=3),
)
FIRST_DAY = date(2024, 3, 28)


@pytest.fixture(scope="session")
def run(day: DayMaker, table: TableMaker) -> Run:
    """Recover one list of days per series, all in one category unless told otherwise."""

    def recover(
        *series: Sequence[Day], categories: Sequence[int] | None = None
    ) -> tuple[list[float], list[str]]:
        rows = [
            day(
                {9: total},
                dt=(FIRST_DAY + timedelta(days=number)).isoformat(),
                product_id=product,
                first_category_id=categories[product] if categories else 0,
            )
            for product, days in enumerate(series)
            for number, (total, _, _) in enumerate(days)
        ]
        last = FIRST_DAY + timedelta(days=max(map(len, series)) - 1)
        flat = np.array([values for days in series for values in days], dtype=np.float64)
        evidence = Evidence(
            read_history(table(*rows), last),
            shares=np.full((1, 24), 1 / 24),
            group=np.zeros(len(flat), dtype=np.int64),
            observed_sales=flat[:, 1],
            observed_share=flat[:, 2],
        )
        found = to_table(evidence, scale_up(evidence, SETTINGS))
        return found["recovered"].to_list(), found["basis"].to_list()

    return recover


def test_observed_sales_are_divided_by_their_share(run: Run) -> None:
    assert run([(3, 3, 0.5), (4, 4, 1)]) == ([6, 4], [SCALED, OBSERVED])


def test_sales_in_flagged_hours_are_a_lower_limit(run: Run) -> None:
    """S / P is 2, but 3 were sold on that day."""
    assert run([(3, 1, 0.5)]) == ([3], [SCALED])


def test_the_smallest_share_is_still_scaled(run: Run) -> None:
    assert run([(5, 5, 1), (1, 1, 0.1)]) == ([5, 10], [OBSERVED, SCALED])
    assert run([(5, 5, 1), (1, 1, 0.09)]) == ([5, 5], [OBSERVED, SERIES_AVERAGE])


def test_a_hidden_day_gets_the_average_of_earlier_recovered_days(run: Run) -> None:
    """The average of 2 and 6. Hidden days do not count, and the later 100 is not used."""
    days = [(2, 2, 1), (3, 3, 0.5), (0, 0, 0), (0, 0, 0), (100, 100, 1)]

    assert run(days) == ([2, 6, 4, 4, 100], [OBSERVED, SCALED, *[SERIES_AVERAGE] * 2, OBSERVED])


def test_the_average_does_not_go_below_sales(run: Run) -> None:
    assert run([(2, 2, 1), (3, 0, 0)]) == ([2, 3], [OBSERVED, SERIES_AVERAGE])


def test_the_average_never_comes_from_another_series(run: Run) -> None:
    recovered, basis = run([(9, 9, 1)], [(1, 0, 0), (0, 0, 0)])

    assert recovered == [9, 1, 0]
    assert basis == [OBSERVED, ACTUAL_SALES, ACTUAL_SALES]


def test_a_new_series_gets_the_median_of_its_category_over_earlier_days(run: Run) -> None:
    """The median of 1, 2 and 30. The 500 of the same day and the other category stay out of it."""
    known = [[(amount, amount, 1), (500, 500, 1)] for amount in (1, 2, 30)]
    other = [(80, 80, 1), (80, 80, 1)]
    new = [(0, 0, 0), (0, 0, 0)]

    recovered, basis = run(*known, other, new, categories=[0, 0, 0, 1, 0])

    assert recovered[-2:] == [0, 2]
    assert basis[-2:] == [ACTUAL_SALES, CATEGORY_MEDIAN]


def test_a_category_with_too_few_earlier_days_is_not_used(run: Run) -> None:
    recovered, basis = run([(4, 4, 1), (4, 4, 1)], [(0, 0, 0), (0.5, 0, 0)])

    assert recovered[-1] == 0.5
    assert basis[-1] == ACTUAL_SALES


def test_later_days_never_change_an_earlier_one(run: Run) -> None:
    """Inside one run too: S and P of later days change, and the first two days do not."""
    start = [(0, 0, 0), (2, 1, 0.4), (0, 0, 0)]

    one, other = (run([*start, (later, later, 1)])[0] for later in (1, 1000))

    assert one[:3] == other[:3] == [0, 2.5, 2.5]
