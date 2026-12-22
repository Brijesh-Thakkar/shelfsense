"""The formula of R2, on numbers that can be worked out by hand."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shelfsense_pipeline.recovery.blend import blend, expected_rate


def one(
    sales: float, share: float, expected: float, trust: float, actual: float | None = None
) -> float:
    numbers = (sales, share, expected, trust, sales if actual is None else actual)
    return float(blend(*(np.array([number]) for number in numbers))[0])


def test_a_day_seen_in_full_keeps_its_sales() -> None:
    assert one(sales=3, share=1, expected=50, trust=4) == 3


def test_a_day_not_seen_gets_the_expected_demand() -> None:
    assert one(sales=0, share=0, expected=2.5, trust=4) == 2.5


def test_a_day_in_between_blends_the_two() -> None:
    """The rate is (4 x 2 + 3) / (4 + 0.5), and half of the day is missing."""
    assert one(sales=3, share=0.5, expected=2, trust=4) == pytest.approx(3 + 11 / 4.5 / 2)


def test_almost_no_trust_scales_the_sales_up_like_r1() -> None:
    assert one(sales=3, share=0.5, expected=50, trust=1e-9) == pytest.approx(6)


def test_a_lot_of_trust_ignores_how_the_day_went() -> None:
    assert one(sales=3, share=0.5, expected=2, trust=1e9) == pytest.approx(3 + 2 * 0.5)


def test_no_sales_pull_the_answer_below_what_was_expected() -> None:
    """The rate is 4 x 2 / 4.5, and half of the day is missing."""
    assert one(sales=0, share=0.5, expected=2, trust=4) == pytest.approx(8 / 4.5 / 2)


def test_sales_in_flagged_hours_are_a_lower_limit() -> None:
    assert one(sales=1, share=0.9, expected=1, trust=1, actual=5) == 5


amounts = st.floats(0, 1000)
shares = st.floats(0, 1)
trusts = st.floats(1e-3, 1e6)


@given(sales=amounts, extra=amounts, share=shares, expected=amounts, trust=trusts)
def test_the_answer_is_never_below_sales(
    sales: float, extra: float, share: float, expected: float, trust: float
) -> None:
    assert one(sales, share, expected, trust, sales + extra) >= sales + extra


@given(sales=amounts, share=shares, expected=amounts, trust=trusts, times=st.floats(1, 1000))
def test_more_trust_moves_the_answer_towards_the_expected_demand(
    sales: float, share: float, expected: float, trust: float, times: float
) -> None:
    def gap(trust: float) -> float:
        numbers = (np.array([number]) for number in (sales, share, expected, trust))
        return abs(float(expected_rate(*numbers)[0]) - expected)

    assert gap(trust * times) <= gap(trust) + 1e-9 * (1 + expected + sales)
    # The part of the day that was not seen gets this rate, so the answer moves the same way.
    whole = sales + expected * (1 - share)
    assert abs(one(sales, share, expected, trust * times) - whole) <= abs(
        one(sales, share, expected, trust) - whole
    ) + 1e-9 * (1 + expected + sales)
