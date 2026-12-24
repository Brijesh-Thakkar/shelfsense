"""The scores of a forecast, against numbers worked out by hand."""

import polars as pl
import pytest
from shelfsense_pipeline.forecast.metrics import (
    COVERAGE_HIGH,
    COVERAGE_LOW,
    PINBALL,
    WIDTH,
    below,
    forecast_metrics,
)
from shelfsense_pipeline.forecast.settings import Interval
from shelfsense_pipeline.judge.metrics import COVERAGE, WAPE, WPE, measure

METRICS = forecast_metrics([0.1, 0.5, 0.9], Interval(0.1, 0.9))
# Inside the range, above it, and below it.
DAYS = pl.DataFrame(
    {
        "truth": [2.0, 6.0, 0.0],
        "never_flagged": [True, True, True],
        "point": [3.0, 3.0, 2.0],
        "q10": [1.0, 1.0, 1.0],
        "q50": [3.0, 3.0, 2.0],
        "q90": [5.0, 4.0, 4.0],
    }
)


def found(days: pl.DataFrame, metric: str) -> float:
    value = measure(days, metric, METRICS)
    assert value is not None
    return value


def test_the_scores_of_three_days() -> None:
    assert found(DAYS, WAPE) == pytest.approx((1 + 3 + 2) / 8)
    assert found(DAYS, WPE) == pytest.approx((1 - 3 + 2) / 8)
    assert found(DAYS, COVERAGE) == pytest.approx(1 / 3)
    assert found(DAYS, WIDTH) == pytest.approx((4 + 3 + 3) / 3)
    assert found(DAYS, below(0.5)) == pytest.approx(2 / 3)


def test_the_pinball_loss_is_the_average_over_the_quantiles() -> None:
    first = (0.1 * 1 + 0.5 * 1 + 0.1 * 3) / 3
    second = (0.1 * 5 + 0.5 * 3 + 0.9 * 2) / 3
    third = (0.9 * 1 + 0.5 * 2 + 0.1 * 4) / 3

    assert found(DAYS, PINBALL) == pytest.approx((first + second + third) / 3)


def test_the_right_quantile_has_the_lowest_pinball_loss() -> None:
    """Of the days 1 to 10, one in ten is above 9."""
    days = pl.DataFrame({"truth": [float(day) for day in range(1, 11)]})
    only = forecast_metrics([0.1, 0.5, 0.9], Interval(0.1, 0.9))[PINBALL][0]
    losses = {
        guess: days.with_columns(q10=pl.lit(0), q50=pl.lit(0), q90=pl.lit(guess))
        .select(only.sum())
        .item()
        for guess in (6.0, 7.5, 9.5, 12.0)
    }

    assert min(losses, key=lambda guess: losses[guess]) == 9.5


def test_coverage_is_a_range_when_the_truth_is_partly_unknown() -> None:
    """FC-6. Only sales above the range are a sure miss on a day with a stockout."""
    flagged = DAYS.with_columns(never_flagged=pl.lit(False))
    both = pl.concat([DAYS, flagged])

    assert found(DAYS, COVERAGE_LOW) == found(DAYS, COVERAGE_HIGH) == found(DAYS, COVERAGE)
    assert found(flagged, COVERAGE_LOW) == 0
    assert found(flagged, COVERAGE_HIGH) == pytest.approx(2 / 3)
    assert found(both, COVERAGE_LOW) == pytest.approx(1 / 6)
    assert found(both, COVERAGE_HIGH) == pytest.approx(3 / 6)
