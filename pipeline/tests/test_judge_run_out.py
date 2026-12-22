"""Pretend run-outs, on days worked out by hand and on random ones."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shelfsense_pipeline.judge.run_out import Hiding, run_out
from shelfsense_pipeline.schema import HOURS_PER_DAY


def one_day(sales: dict[int, float], stock: float) -> Hiding:
    hours = np.array([[sales.get(hour, 0.0) for hour in range(HOURS_PER_DAY)]])
    return run_out(hours, np.array([stock]))


def flagged(hiding: Hiding) -> list[int]:
    return [hour for hour, gone in enumerate(hiding.gone[0]) if gone]


def visible(hiding: Hiding) -> dict[int, float]:
    return {hour: sale for hour, sale in enumerate(hiding.sales[0].tolist()) if sale}


def test_the_run_out_hour_keeps_what_the_stock_covered_and_has_no_flag() -> None:
    hiding = one_day({8: 1, 10: 2, 15: 3}, stock=2.5)

    assert visible(hiding) == {8: 1, 10: 1.5}
    assert flagged(hiding) == list(range(11, 24))


def test_no_stock_hides_the_whole_day() -> None:
    hiding = one_day({0: 1, 8: 1}, stock=0)

    assert visible(hiding) == {}
    assert flagged(hiding) == list(range(24))


def test_stock_equal_to_the_sales_hides_no_sale_but_flags_the_rest() -> None:
    hiding = one_day({8: 1, 20: 1.5}, stock=2.5)

    assert visible(hiding) == {8: 1, 20: 1.5}
    assert flagged(hiding) == [21, 22, 23]


def test_running_out_in_the_first_hour() -> None:
    hiding = one_day({0: 2, 8: 1}, stock=0.5)

    assert visible(hiding) == {0: 0.5}
    assert flagged(hiding) == list(range(1, 24))


def test_running_out_in_the_last_hour_leaves_no_flag() -> None:
    hiding = one_day({8: 1, 23: 2}, stock=1.5)

    assert visible(hiding) == {8: 1, 23: 0.5}
    assert flagged(hiding) == []


@pytest.mark.parametrize("stock", [3.5, float("inf")])
def test_stock_that_lasts_hides_nothing(stock: float) -> None:
    hiding = one_day({8: 1, 23: 2}, stock)

    assert visible(hiding) == {8: 1, 23: 2}
    assert flagged(hiding) == []


tenths = st.integers(0, 50).map(lambda steps: steps / 10)


@given(st.lists(tenths, min_size=HOURS_PER_DAY, max_size=HOURS_PER_DAY), st.floats(0, 200))
def test_visible_and_hidden_sales_always_add_up_to_the_truth(
    sales: list[float], stock: float
) -> None:
    truth = np.array([sales])
    hiding = run_out(truth, np.array([stock]))
    shown, gone = hiding.sales[0], hiding.gone[0]
    hidden = truth[0] - shown

    assert shown.sum() == pytest.approx(min(stock, sum(sales)), abs=1e-9)
    assert shown.sum() + hidden.sum() == pytest.approx(sum(sales), abs=1e-9)
    assert (shown >= 0).all() and (hidden >= 0).all()
    assert (shown[gone] == 0).all()
    # The flags are one block that lasts until the end of the day.
    assert (np.diff(gone.astype(int)) >= 0).all()
    # Before the run-out hour nothing changes.
    if gone.any() and (first := int(gone.argmax())) > 0:
        assert (shown[: first - 1] == truth[0, : first - 1]).all()
