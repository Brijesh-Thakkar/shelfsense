"""The recovery settings keep tuning, judging and testing apart, and refuse bad values."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
from shelfsense_pipeline.dataset.settings import load_settings
from shelfsense_pipeline.profile.settings import DaySpan, load_profile_settings
from shelfsense_pipeline.recovery.settings import SCALING_METHODS, load_recovery_settings

CONFIG = Path(__file__).parents[2] / "config"
SETTINGS = load_recovery_settings(CONFIG / "recovery.yaml")


def days(span: DaySpan) -> set[int]:
    return set(range(span.first, span.last + 1))


def test_tuning_judging_and_test_days_do_not_overlap() -> None:
    periods = load_settings(CONFIG / "data.yaml").validation.periods
    first_day = periods["train"].first_day
    test_week = DaySpan(
        *(
            (day - first_day).days + 1
            for day in (periods["eval"].first_day, periods["eval"].last_day)
        )
    )
    assert test_week == DaySpan(91, 97)

    uses = [days(SETTINGS.tuning_days), days(SETTINGS.judging_days), days(test_week)]

    assert [len(use) for use in uses] == [20, 28, 7]
    for one, other in combinations(uses, 2):
        assert one.isdisjoint(other)


def test_the_judging_days_are_the_validation_folds() -> None:
    folds = load_profile_settings(CONFIG / "profile.yaml").validation_folds

    assert days(SETTINGS.judging_days) == set().union(*map(days, folds))


def test_the_three_exposures_of_rec_3_are_allowed() -> None:
    assert SETTINGS.allowed_last_hour_exposures == [0.5, 0.75, 1]
    for exposure in SETTINGS.allowed_last_hour_exposures:
        changed = replace(SETTINGS, last_hour_exposure={"r1": exposure, "r2": exposure})
        assert {changed.exposure_of(method) for method in SCALING_METHODS} == {exposure}


def test_a_method_that_does_not_weigh_days_counts_the_hour_in_full() -> None:
    assert SETTINGS.exposure_of("r0") == 1


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"last_hour_exposure": dict.fromkeys(SCALING_METHODS, 0.6)}, "one of: 0.5, 0.75, 1"),
        ({"last_hour_exposure": {"R1": 1}}, "needs a value for: r1, r2"),
        ({"always_observed_hours": [24]}, "from 0 to 23"),
        ({"night_report_hours": [-1]}, "from 0 to 23"),
        ({"store_clusters": 0}, "at least 1"),
        ({"pattern_lean_days": 0}, "above 0"),
        ({"smallest_share_to_scale": 0}, "above 0 and at most 1"),
    ],
)
def test_a_bad_value_is_refused(change: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        replace(SETTINGS, **change)
