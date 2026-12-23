"""FC-4: quantiles never cross and never go below 0."""

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from shelfsense_pipeline.forecast.quantiles import MEAN, MEDIAN, column, in_order, points
from shelfsense_pipeline.recovery.history import Floats


@given(arrays(np.float64, (4, 7), elements=st.floats(-1e6, 1e6)))
def test_any_numbers_come_out_in_order_and_not_below_zero(values: Floats) -> None:
    ordered = in_order(values)

    assert (np.diff(ordered, axis=1) >= 0).all()
    assert (ordered >= 0).all()
    assert np.array_equal(in_order(ordered), ordered)


@given(arrays(np.float64, (3, 7), elements=st.floats(0, 1e6)))
def test_numbers_that_are_right_already_only_change_places(values: Floats) -> None:
    assert np.array_equal(np.sort(in_order(values)), np.sort(values))


@pytest.mark.parametrize("wrong", [np.nan, np.inf])
def test_a_missing_quantile_is_an_error(wrong: float) -> None:
    with pytest.raises(ValueError, match="not a number"):
        in_order(np.array([[0.0, wrong]]))


def test_the_point_is_the_median_or_the_plain_average() -> None:
    levels = [0.05, 0.5, 0.95]
    row = pl.DataFrame({"q05": [1.0], "q50": [2.0], "q95": [6.0]})

    assert [column(level) for level in levels] == row.columns
    assert row.select(**points(levels)).row(0, named=True) == {MEDIAN: 2.0, MEAN: 3.0}
