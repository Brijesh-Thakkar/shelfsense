"""Typed settings, read from `config/recovery.yaml`."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from shelfsense_pipeline.features.settings import (
    FEATURE_SETTINGS,
    FeatureSettings,
    load_feature_settings,
)
from shelfsense_pipeline.profile.settings import DaySpan
from shelfsense_pipeline.schema import HOURS_PER_DAY

RECOVERY_SETTINGS: Final = Path("config/recovery.yaml")
# The methods that weigh a day by the share of it that was seen.
SCALING_METHODS: Final = ("r1",)
# The model of expected demand must stay small.
MOST_ROUNDS: Final = 200


@dataclass(frozen=True, slots=True)
class MinimumRows:
    pattern: int
    series_average: int
    category_median: int


@dataclass(frozen=True, slots=True)
class ExpectedSettings:
    """The model of expected demand. Days count from 1."""

    first_training_day: int
    first_model_day: int
    days_per_model: int
    training_series: int
    series_seed: int
    smallest: float
    rounds: int
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not 1 < self.first_training_day < self.first_model_day:
            raise ValueError("the model needs training days, and each needs a day before it")
        if not 1 <= self.rounds <= MOST_ROUNDS:
            raise ValueError(f"rounds must be from 1 to {MOST_ROUNDS}")
        if self.smallest <= 0:
            raise ValueError("the smallest expected demand must be above 0")


@dataclass(frozen=True, slots=True)
class GammaPoissonSettings:
    expected: ExpectedSettings


@dataclass(frozen=True, slots=True)
class RecoverySettings:
    tuning_days: DaySpan
    judging_days: DaySpan
    last_hour_exposure: Mapping[str, float]
    allowed_last_hour_exposures: Sequence[float]
    always_observed_hours: Sequence[int]
    night_report_hours: Sequence[int]
    night_report_difference: float
    store_clusters: int
    pattern_lean_days: float
    smallest_share_to_scale: float
    minimum_rows: MinimumRows
    seeds: Sequence[int]
    r2: GammaPoissonSettings
    features: FeatureSettings

    def __post_init__(self) -> None:
        """Runs for a changed copy too, so an experiment cannot use a value that is not allowed."""
        if set(self.last_hour_exposure) != set(SCALING_METHODS):
            raise ValueError(f"last_hour_exposure needs a value for: {', '.join(SCALING_METHODS)}")
        if not set(self.last_hour_exposure.values()) <= set(self.allowed_last_hour_exposures):
            allowed = ", ".join(map(str, self.allowed_last_hour_exposures))
            raise ValueError(f"last_hour_exposure must be one of: {allowed}")
        hours = {*self.always_observed_hours, *self.night_report_hours}
        if not hours <= set(range(HOURS_PER_DAY)):
            raise ValueError(f"hours must be from 0 to {HOURS_PER_DAY - 1}")
        if self.store_clusters < 1:
            raise ValueError("store_clusters must be at least 1")
        if self.pattern_lean_days <= 0:
            raise ValueError("pattern_lean_days must be above 0")
        if not 0 < self.smallest_share_to_scale <= 1:
            raise ValueError("smallest_share_to_scale must be above 0 and at most 1")

    def exposure_of(self, method: str) -> float:
        """A method that does not weigh days, such as R0, counts the hour in full."""
        return self.last_hour_exposure.get(method, 1)


def load_recovery_settings(path: Path) -> RecoverySettings:
    """Read the settings. A bad value, or a missing or misspelt setting, is an error.

    The features are those of the file next to it, because R2 uses them too.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RecoverySettings(
        **raw
        | {
            "tuning_days": DaySpan(**raw["tuning_days"]),
            "judging_days": DaySpan(**raw["judging_days"]),
            "minimum_rows": MinimumRows(**raw["minimum_rows"]),
            "r2": GammaPoissonSettings(expected=ExpectedSettings(**raw["r2"]["expected"])),
            "features": load_feature_settings(path.with_name(FEATURE_SETTINGS.name)),
        }
    )
