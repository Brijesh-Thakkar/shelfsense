"""The weights of the demand check: worked out by hand, and against a known demand."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.forecast.metrics import PINBALL, forecast_metrics, weighted
from shelfsense_pipeline.forecast.quantiles import POINT
from shelfsense_pipeline.forecast.settings import Interval
from shelfsense_pipeline.forecast.weights import (
    WEIGHT,
    average_median,
    day_weights,
    stock_lasts,
)
from shelfsense_pipeline.gates.settings import load_gate_settings
from shelfsense_pipeline.judge.metrics import COVERAGE, WPE, measure
from shelfsense_pipeline.recovery.history import Bools, Floats

CONFIG = Path(__file__).parents[2] / "config"
SETTINGS = load_gate_settings(CONFIG / "gates.yaml").demand_check.weights


def days_of(sales: Floats, in_stock: Bools, tier: str = "low") -> pl.DataFrame:
    return pl.DataFrame({"truth": sales, "never_flagged": in_stock}).with_columns(tier=pl.lit(tier))


def test_the_stock_level_by_hand() -> None:
    """Five days. Stock was 1 on one of them, and 3 on another. The rest stayed in stock."""
    amount = np.array([3.0, 1.0, 2.0, 1.0, 4.0])
    ran_out = np.array([True, True, False, False, False])

    # Of five days with a stock of at least 1, one had 1. Of two with at least 3, one had 3.
    lasts = stock_lasts(amount, ran_out)

    np.testing.assert_allclose(lasts, [0.4, 0.8, 0.8, 0.8, 0.4])


def test_the_weights_by_hand() -> None:
    days = days_of(np.array([3.0, 1.0, 2.0, 1.0, 4.0]), np.array([False, False, True, True, True]))

    weights = day_weights(days, np.ones(5), SETTINGS)

    np.testing.assert_allclose(weights, [0, 0, 1.25, 1.25, 2.5])
    # The busiest day was in stock and no weight is capped, so they average exactly 1.
    assert weights.mean() == pytest.approx(1)


def test_a_small_median_and_a_high_weight_are_limited() -> None:
    sales = np.append(np.linspace(0, 1, 99), 2.0)
    in_stock = np.append(np.zeros(99, dtype=bool), True)

    weights = day_weights(days_of(sales, in_stock), np.zeros(100), SETTINGS)
    free = day_weights(days_of(sales, in_stock), np.ones(100), replace(SETTINGS, largest_weight=99))

    assert weights[-1] == SETTINGS.largest_weight
    assert free[-1] == 99
    assert weights.is_finite().all()


def test_each_tier_has_its_own_stock_level() -> None:
    sales = np.array([1.0, 2.0])
    always = days_of(sales, np.array([True, True]))
    out = days_of(sales, np.array([False, True]), "high")

    weights = day_weights(pl.concat([always, out]), np.ones(4), SETTINGS)

    assert weights.to_list() == [1, 1, 0, 2]


def test_weights_bring_back_the_demand_that_stockouts_hide() -> None:
    """Demand is known here. In-stock days alone look far too quiet, and weighted ones do not."""
    rng = np.random.default_rng(5)
    level = rng.lognormal(0, 0.5, 200_000)
    demand, stock = (
        level * rng.gamma(4, 1 / 4, level.size),
        level * rng.lognormal(0, 0.5, level.size),
    )
    in_stock = stock > demand
    days = days_of(np.minimum(demand, stock), in_stock)

    weight = day_weights(days, level, SETTINGS).to_numpy()

    assert demand[in_stock].mean() < 0.85 * demand.mean()
    assert np.average(demand, weights=weight) == pytest.approx(demand.mean(), rel=0.02)
    assert np.average(demand > 2, weights=weight) == pytest.approx((demand > 2).mean(), rel=0.03)
    assert weight.mean() == pytest.approx(1, abs=0.01)


def test_the_scale_is_the_average_of_the_medians() -> None:
    frames = {"b2": pl.DataFrame({"q50": [1.0, 2.0]}), "m1": pl.DataFrame({"q50": [3.0, 2.0]})}

    assert average_median(frames, ["b2", "m1"]).tolist() == [2, 2]
    assert average_median(frames, ["m1"]).tolist() == [3, 2]


def test_a_weight_counts_a_day_that_many_times() -> None:
    days = pl.DataFrame(
        {
            "truth": [1.0, 4.0],
            POINT: [2.0, 2.0],
            "q10": [0.5, 1.0],
            "q50": [2.0, 2.0],
            "q90": [3.0, 3.0],
            "never_flagged": [True, True],
            WEIGHT: [1.0, 3.0],
        }
    )
    plain = forecast_metrics([0.1, 0.5, 0.9], Interval(0.1, 0.9))
    copies = pl.concat([days[:1], *[days[1:]] * 3])

    for metric in (PINBALL, COVERAGE, WPE):
        expected = measure(copies, metric, plain)
        assert measure(days, metric, weighted(plain)) == pytest.approx(expected)
