"""Typed settings, read from `config/forecast.yaml`."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any, Final

import yaml

from shelfsense_pipeline.dataset.settings import Range
from shelfsense_pipeline.features.settings import FEATURE_SETTINGS, load_feature_settings
from shelfsense_pipeline.profile.settings import DaySpan

FORECAST_SETTINGS: Final = Path("config/forecast.yaml")
TUNING: Final = "tuning"
JUDGING: Final = "judging"
# The limits set by the owner for the first models.
MOST_ROUNDS: Final = 300
MOST_OPTIONS: Final = 3


@dataclass(frozen=True, slots=True)
class Interval:
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class ErrorSettings:
    """Which earlier forecasts of a baseline give its errors."""

    days: int
    first_day: int
    minimum: int

    def __post_init__(self) -> None:
        if min(self.days, self.first_day, self.minimum) < 1:
            raise ValueError("the errors of a baseline need at least one day and one error")


@dataclass(frozen=True, slots=True)
class SimilarDays:
    days_per_step: float
    same: float
    free_for_working: float
    distance: Range
    smallest_average: float
    treated_as_working: Sequence[date]


@dataclass(frozen=True, slots=True)
class ModelSettings:
    training_series: int
    series_seed: int
    draw_seed: int
    rounds: int
    options: Mapping[str, Mapping[str, Any]]
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not 1 <= self.rounds <= MOST_ROUNDS:
            raise ValueError(f"rounds must be from 1 to {MOST_ROUNDS}")
        if not 1 <= len(self.options) <= MOST_OPTIONS:
            raise ValueError(f"compare from 1 to {MOST_OPTIONS} options")


@dataclass(frozen=True, slots=True)
class Chosen:
    """The picks of the tuning days: one option for both models, and a point forecast for each."""

    option: str
    point: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ForecastSettings:
    quantiles: Sequence[float]
    interval: Interval
    cutoffs: Mapping[str, Sequence[int]]
    point_tolerance: float
    expected_wpe: Range
    baseline_errors: ErrorSettings
    similar_days: SimilarDays
    model: ModelSettings
    chosen: Chosen | None
    days_ahead: int

    def __post_init__(self) -> None:
        levels = list(self.quantiles)
        if levels != sorted(set(levels)) or not 0 < levels[0] <= levels[-1] < 1:
            raise ValueError("the quantiles must rise, between 0 and 1")
        if not {self.interval.lower, 0.5, self.interval.upper} <= set(levels):
            raise ValueError("the quantiles must hold the median and both ends of the interval")
        if set(self.cutoffs) != {TUNING, JUDGING}:
            raise ValueError(f"cutoffs needs a list for {TUNING} and one for {JUDGING}")
        if self.chosen and self.chosen.option not in self.model.options:
            raise ValueError("the chosen option is not one of the options")
        for cutoffs in self.cutoffs.values():
            if any(late - early != self.days_ahead for early, late in pairwise(cutoffs)):
                raise ValueError(f"the cutoffs must be {self.days_ahead} days apart")
        if self.days_of(TUNING).last >= self.days_of(JUDGING).first:
            raise ValueError("the tuning days must end before the judging days")

    def days_of(self, label: str) -> DaySpan:
        """The days that the cutoffs forecast, both ends included."""
        cutoffs = self.cutoffs[label]
        return DaySpan(cutoffs[0] + 1, cutoffs[-1] + self.days_ahead)


def load_forecast_settings(path: Path) -> ForecastSettings:
    """Read the settings. A bad value, or a missing or misspelt setting, is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    similar = raw["similar_days"]
    return ForecastSettings(
        **raw
        | {
            "interval": Interval(**raw["interval"]),
            "expected_wpe": Range(**raw["expected_wpe"]),
            "baseline_errors": ErrorSettings(**raw["baseline_errors"]),
            "similar_days": SimilarDays(**similar | {"distance": Range(**similar["distance"])}),
            "model": ModelSettings(**raw["model"]),
            "chosen": Chosen(**raw["chosen"]) if raw["chosen"] else None,
            "days_ahead": load_feature_settings(path.with_name(FEATURE_SETTINGS.name)).max_horizon,
        }
    )
