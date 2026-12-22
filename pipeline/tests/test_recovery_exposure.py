"""S and P on days whose answer is worked out by hand."""

from collections.abc import Callable, Collection
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shelfsense_pipeline.recovery.exposure import measure_exposure
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.settings import load_recovery_settings

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]
type Measure = Callable[..., tuple[float, float]]

SETTINGS = replace(
    load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml"),
    last_hour_exposure=0.5,
)
# Hours 8 to 17 hold a tenth of the day each, and the other hours hold nothing.
SHARES = np.array([[0.1 if 8 <= hour <= 17 else 0.0 for hour in range(24)]])
# One sale of 1 in each of those hours, so S is easy to count.
SALES = dict.fromkeys(range(8, 18), 1.0)


@pytest.fixture(scope="session")
def measure(day: DayMaker, table: TableMaker) -> Measure:
    def run(
        out: Collection[int],
        exposure: float = 0.5,
        always: Collection[int] = (),
        sales: dict[int, float] | None = None,
    ) -> tuple[float, float]:
        rows = table(day(SALES if sales is None else sales, out=out))
        settings = replace(
            SETTINGS, last_hour_exposure=exposure, always_observed_hours=list(always)
        )
        history = read_history(rows, date(2024, 3, 28))
        found = measure_exposure(history, SHARES, np.array([0]), settings)
        return float(found[0][0]), float(found[1][0])

    return run


def test_no_stockout_shows_everything(measure: Measure) -> None:
    assert measure(out=[]) == (10, 1)


def test_out_all_day_shows_nothing(measure: Measure) -> None:
    """Its sales in flagged hours are not evidence, so S is 0 too."""
    assert measure(out=range(24)) == (0, 0)


@pytest.mark.parametrize(("exposure", "share"), [(0.5, 0.75), (0.75, 0.775), (1, 0.8)])
def test_a_stockout_at_closing_for_each_exposure(
    measure: Measure, exposure: float, share: float
) -> None:
    """Hours 16 and 17 are hidden. Hour 15 keeps its sales, but only part of its share."""
    assert measure(out=range(16, 24), exposure=exposure) == pytest.approx((8, share))


def test_a_stockout_with_a_restock(measure: Measure) -> None:
    """Hours 11 and 12 are hidden and hour 10 is half seen. Hour 13 counts in full."""
    assert measure(out=[11, 12]) == pytest.approx((8, 0.75))


def test_two_separate_stockouts(measure: Measure) -> None:
    """Each has its own hour before it: hours 9 and 14."""
    assert measure(out=[10, 15, 16]) == pytest.approx((7, 0.6))


def test_the_only_hour_between_two_stockouts_is_before_one(measure: Measure) -> None:
    assert measure(out=[10, 12]) == pytest.approx((8, 0.7))


def test_an_item_that_is_out_at_midnight_has_no_hour_before(measure: Measure) -> None:
    assert measure(out=range(9)) == pytest.approx((9, 0.9))


def test_a_stockout_in_the_last_hour(measure: Measure) -> None:
    """Hours 22 and 23 hold no share here, so P stays 1. Sales in the flagged hour leave S."""
    assert measure(out=[23], sales={9: 1.0, 23: 2.0}) == pytest.approx((1, 1))


def test_an_always_observed_hour_ignores_its_flag(measure: Measure) -> None:
    """With hour 9 seen, the stockout starts at hour 10, and hour 9 is the one before it."""
    assert measure(out=[9, 10]) == pytest.approx((8, 0.75))
    assert measure(out=[9, 10], always=[9]) == pytest.approx((9, 0.85))
    assert measure(out=range(24), always=[9]) == pytest.approx((1, 0.05))


@given(out=st.sets(st.integers(0, 23)), exposure=st.sampled_from([0.5, 0.75, 1]))
def test_s_and_p_stay_in_their_limits(measure: Measure, out: set[int], exposure: float) -> None:
    sales, share = measure(out=out, exposure=exposure)

    assert 0 <= sales <= 10
    assert 0 <= share <= 1
    assert sales == pytest.approx(len(set(SALES) - out))
    assert share <= sales / 10 + 1e-9, "the hour before a stockout can only take exposure away"


def test_each_day_uses_the_pattern_of_its_group(day: DayMaker, table: TableMaker) -> None:
    rows = table(*(day(SALES, out=[17], product_id=product) for product in (1, 2)))
    late = np.eye(24)[[17]]

    _, share = measure_exposure(
        read_history(rows, date(2024, 3, 28)), np.vstack([SHARES, late]), np.array([1, 0]), SETTINGS
    )

    assert share == pytest.approx([0, 0.85])
