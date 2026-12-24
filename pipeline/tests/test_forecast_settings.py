"""The settings of the forecasts are complete, and a bad one is refused."""

from dataclasses import replace
from pathlib import Path

import pytest
from shelfsense_pipeline.forecast.settings import (
    JUDGING,
    TUNING,
    ForecastSettings,
    load_forecast_settings,
)
from shelfsense_pipeline.recovery.settings import load_recovery_settings

CONFIG = Path(__file__).parents[2] / "config"
SETTINGS = load_forecast_settings(CONFIG / "forecast.yaml")


def test_the_days_are_the_tuning_and_judging_days_of_recovery() -> None:
    recovery = load_recovery_settings(CONFIG / "recovery.yaml")

    tuning, judging = SETTINGS.days_of(TUNING), SETTINGS.days_of(JUDGING)

    assert (tuning.first, tuning.last) == (42, 62)
    assert tuning.last == recovery.tuning_days.last
    assert judging == recovery.judging_days


def with_cutoffs(tuning: list[int], judging: list[int]) -> ForecastSettings:
    return replace(SETTINGS, cutoffs={TUNING: tuning, JUDGING: judging})


@pytest.mark.parametrize("quantiles", [[0.1, 0.9], [0.1, 0.9, 0.5], [0, 0.1, 0.5, 0.9]])
def test_quantiles_that_cannot_work_are_refused(quantiles: list[float]) -> None:
    with pytest.raises(ValueError, match="the quantiles must"):
        replace(SETTINGS, quantiles=quantiles)


@pytest.mark.parametrize("tuning", [[41, 48, 57], [41, 41], [55, 48]])
def test_cutoffs_whose_weeks_overlap_or_leave_a_gap_are_refused(tuning: list[int]) -> None:
    with pytest.raises(ValueError, match="7 days apart"):
        with_cutoffs(tuning, [62])


def test_a_judging_day_cannot_become_a_tuning_day() -> None:
    with pytest.raises(ValueError, match="must end before the judging days"):
        with_cutoffs([41, 48, 55, 62], [62])
    with pytest.raises(ValueError, match="needs a list for tuning"):
        replace(SETTINGS, cutoffs={TUNING: [41]})


def test_the_models_stay_small() -> None:
    with pytest.raises(ValueError, match="rounds must be from 1 to 300"):
        replace(SETTINGS.model, rounds=301)
    with pytest.raises(ValueError, match="from 1 to 3 options"):
        replace(SETTINGS.model, options={str(count): {} for count in range(4)})
    with pytest.raises(ValueError, match="at least one day"):
        replace(SETTINGS.baseline_errors, minimum=0)
