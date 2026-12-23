"""The two rules of the tuning days, on made-up numbers."""

from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.forecast.choose import (
    known_days,
    pick_option,
    pick_point,
    point_values,
    score,
)
from shelfsense_pipeline.forecast.quantiles import MEAN, MEDIAN, column
from shelfsense_pipeline.forecast.settings import load_forecast_settings
from shelfsense_pipeline.judge.choose import Value
from shelfsense_pipeline.judge.metrics import WAPE

SETTINGS = load_forecast_settings(Path(__file__).parents[2] / "config" / "forecast.yaml")


def test_neither_model_can_choose_the_settings_alone() -> None:
    losses = {
        "small": {"b2": 0.10, "m1": 0.30},
        "medium": {"b2": 0.18, "m1": 0.18},
        "large": {"b2": 0.30, "m1": 0.10},
    }

    assert pick_option(losses) == "medium"


def test_the_lowest_wape_wins_unless_the_other_is_close_and_less_biased() -> None:
    median = Value(0.400, -0.05)

    assert pick_point({MEDIAN: median, MEAN: Value(0.404, 0.01)}, SETTINGS) == MEAN
    assert pick_point({MEDIAN: median, MEAN: Value(0.406, 0.01)}, SETTINGS) == MEDIAN
    assert pick_point({MEDIAN: median, MEAN: Value(0.404, 0.06)}, SETTINGS) == MEDIAN


def test_choices_use_only_days_with_a_known_truth() -> None:
    quantiles = {column(level): [1.0, 1.0] for level in SETTINGS.quantiles} | {"q95": [8.0, 8.0]}
    days = pl.DataFrame({"truth": [2.0, 50.0], "never_flagged": [True, False], **quantiles})

    found = point_values(known_days(days), SETTINGS)

    assert found == {MEDIAN: Value(0.5, -0.5), MEAN: Value(0.0, 0.0)}


def test_no_day_to_choose_by_is_an_error() -> None:
    days = pl.DataFrame({"truth": [0.0], "point": [1.0], "never_flagged": [True]})

    with pytest.raises(ValueError, match="no day to work out wape"):
        score(days, WAPE, SETTINGS)
