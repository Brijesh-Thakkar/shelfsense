"""B0, and quantiles from a baseline's own earlier errors."""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.features.panel import Panel
from shelfsense_pipeline.features.view import View
from shelfsense_pipeline.forecast.baselines import (
    earlier_errors,
    error_quantiles,
    forecast_with_errors,
    same_weekday_last_week,
)
from shelfsense_pipeline.forecast.data import ANY_FLAG, cut, forecast_panel
from shelfsense_pipeline.forecast.settings import load_forecast_settings
from shelfsense_pipeline.recovery.history import Floats
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_forecast_settings(Path(__file__).parents[2] / "config" / "forecast.yaml")
CUTOFF = date(2024, 5, 7)


@pytest.fixture(scope="module")
def panel(tiny: Dataset) -> Panel:
    return forecast_panel(cut(tiny.train.lazy(), tiny.train.lazy(), CUTOFF, 7))


def test_b0_is_the_same_weekday_of_the_last_known_week(panel: Panel, tiny: Dataset) -> None:
    found = forecast_with_errors(
        panel, same_weekday_last_week, np.zeros(panel.history.series.height, np.int64), SETTINGS
    )

    sales = tiny.train.select(
        pl.col("store_id", "product_id").cast(pl.Int32),
        target=pl.col("dt").str.to_date() + pl.duration(days=7),
        expected=pl.col("sale_amount"),
    )
    both = found.with_columns(target=pl.col("as_of") + pl.duration(days="horizon")).join(
        sales, on=["store_id", "product_id", "target"], how="left"
    )
    assert both["expected"].null_count() == 0
    assert np.allclose(both["point"], both["expected"])


def test_errors_come_from_known_days_up_to_the_cutoff_only(panel: Panel) -> None:
    """A rule that says 0 has the sales as its error, so every used day can be recognised."""
    tier = np.arange(panel.history.series.height) % 3
    made_on: list[date] = []

    def nothing(view: View) -> Floats:
        made_on.append(view.as_of)
        return np.zeros((len(tier), 7))

    errors = earlier_errors(panel, nothing, tier, SETTINGS)

    assert made_on == [CUTOFF - timedelta(days=back) for back in range(27, 0, -1)]
    sales, known = panel.history.values["sale_amount"], panel.history.values[ANY_FLAG] == 0
    for number in range(3):
        for horizon in range(1, 8):
            # The first forecast is made on day 14, and the last target day is the cutoff.
            days = slice(14 + horizon - 1, 41)
            mine = tier == number
            expected = sales[mine][:, days][known[mine][:, days]]
            assert sorted(errors[number][horizon - 1]) == sorted(expected)


def test_a_group_with_too_few_errors_uses_those_of_all_tiers() -> None:
    settings = replace(SETTINGS, baseline_errors=replace(SETTINGS.baseline_errors, minimum=3))
    enough, few = np.array([1.0, 1.0, 1.0]), np.array([9.0])

    found = error_quantiles([[enough] * 7, [few] * 7, [np.empty(0)] * 7], settings)

    assert (found[0] == 1).all()
    assert np.array_equal(found[1], np.tile(np.quantile([1, 1, 1, 9], settings.quantiles), (7, 1)))
    assert np.array_equal(found[1], found[2])
    with pytest.raises(ValueError, match="no earlier error is known 1 days ahead"):
        error_quantiles([[np.empty(0)] * 7], settings)


def test_the_quantiles_are_the_point_plus_the_errors(panel: Panel) -> None:
    """A rule that is always 1 too low gets quantiles around the sales, and never below 0."""

    def shifted(view: View) -> Floats:
        return np.full((panel.history.series.height, 7), 2.0)

    tier = np.zeros(panel.history.series.height, np.int64)
    found = forecast_with_errors(panel, shifted, tier, SETTINGS)
    errors = error_quantiles(earlier_errors(panel, shifted, tier, SETTINGS), SETTINGS)

    for horizon in range(1, 8):
        row = (
            found.filter(pl.col("horizon") == horizon).select(pl.selectors.starts_with("q")).row(0)
        )
        assert row == pytest.approx(np.maximum(2 + errors[0, horizon - 1], 0))
    assert (found["point"] == 2).all()
