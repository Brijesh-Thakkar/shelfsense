"""Typed settings, read from `config/recovery.yaml`."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from shelfsense_pipeline.dataset.settings import Range
from shelfsense_pipeline.features.settings import (
    FEATURE_SETTINGS,
    FeatureSettings,
    load_feature_settings,
)
from shelfsense_pipeline.profile.settings import PROFILE_SETTINGS, DaySpan, load_profile_settings
from shelfsense_pipeline.profile.tiers import TIER_CUTS, TierCuts, load_cuts
from shelfsense_pipeline.schema import HOURS_PER_DAY

RECOVERY_SETTINGS: Final = Path("config/recovery.yaml")
# The methods that count only a part of the hour before a stockout as observed.
EXPOSURE_METHODS: Final = ("r1", "r2", "r3")
# Every model must stay small.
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
class TrustSettings:
    """How k is estimated."""

    split_hours: Sequence[int]
    minimum_days: int
    start: float
    limits: Range

    def __post_init__(self) -> None:
        if not self.split_hours or not set(self.split_hours) <= set(range(1, HOURS_PER_DAY)):
            raise ValueError(f"a day can be split at hours 1 to {HOURS_PER_DAY - 1}")
        if not 0 < self.limits.min <= self.start <= self.limits.max:
            raise ValueError("the limits of k must be above 0, and hold its start value")


@dataclass(frozen=True, slots=True)
class SpreadSettings:
    """How the variance is fitted."""

    groups: int
    minimum_days: int

    def __post_init__(self) -> None:
        if not 2 <= self.groups <= self.minimum_days:
            raise ValueError("a line needs at least 2 groups, and a day in each")


@dataclass(frozen=True, slots=True)
class GammaPoissonSettings:
    trust_by_tier: bool
    interval: float
    expected: ExpectedSettings
    trust: TrustSettings
    spread: SpreadSettings

    def __post_init__(self) -> None:
        if not 0 < self.interval < 1:
            raise ValueError("the interval must hold a share of days between 0 and 1")


@dataclass(frozen=True, slots=True)
class HourlySettings:
    """R3, the model of the sales in one hour."""

    tweedie_power: float
    allowed_tweedie_powers: Sequence[float]
    hours_per_day: int
    most_hours: int
    sample_seed: int
    rounds: int
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.tweedie_power not in self.allowed_tweedie_powers:
            allowed = ", ".join(map(str, self.allowed_tweedie_powers))
            raise ValueError(f"tweedie_power must be one of: {allowed}")
        if not all(1 < power < 2 for power in self.allowed_tweedie_powers):
            raise ValueError("a Tweedie power must be between 1 and 2")
        if not 1 <= self.rounds <= MOST_ROUNDS:
            raise ValueError(f"rounds must be from 1 to {MOST_ROUNDS}")


@dataclass(frozen=True, slots=True)
class RecoverySettings:
    tuning_days: DaySpan
    judging_days: DaySpan
    chosen_method: str
    last_hour_exposure: Mapping[str, float]
    allowed_last_hour_exposures: Sequence[float]
    choice_tolerance: float
    always_observed_hours: Sequence[int]
    night_report_hours: Sequence[int]
    night_report_difference: float
    store_clusters: int
    pattern_lean_days: float
    smallest_share_to_scale: float
    minimum_rows: MinimumRows
    seeds: Sequence[int]
    r2: GammaPoissonSettings
    r3: HourlySettings
    features: FeatureSettings
    tiers: TierCuts
    tier_level_decimals: int

    def __post_init__(self) -> None:
        """Runs for a changed copy too, so an experiment cannot use a value that is not allowed."""
        if self.chosen_method not in EXPOSURE_METHODS:
            raise ValueError(f"chosen_method must be one of: {', '.join(EXPOSURE_METHODS)}")
        if set(self.last_hour_exposure) != set(EXPOSURE_METHODS):
            raise ValueError(f"last_hour_exposure needs a value for: {', '.join(EXPOSURE_METHODS)}")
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
        if not 1 <= self.r3.hours_per_day * self.judging_days.last <= self.r3.most_hours:
            raise ValueError(f"R3 may learn from {self.r3.most_hours:,} hours at most")

    def exposure_of(self, method: str) -> float:
        """A method that does not weigh days, such as R0, counts the hour in full."""
        return self.last_hour_exposure.get(method, 1)


def load_recovery_settings(path: Path) -> RecoverySettings:
    """Read the settings. A bad value, or a missing or misspelt setting, is an error.

    R2 also uses the features and the demand tiers, which have their own files next to this one.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    r2, trust = raw["r2"], raw["r2"]["trust"]
    profile = load_profile_settings(path.with_name(PROFILE_SETTINGS.name))
    return RecoverySettings(
        **raw
        | {
            "tuning_days": DaySpan(**raw["tuning_days"]),
            "judging_days": DaySpan(**raw["judging_days"]),
            "minimum_rows": MinimumRows(**raw["minimum_rows"]),
            "r2": GammaPoissonSettings(
                **r2
                | {
                    "expected": ExpectedSettings(**r2["expected"]),
                    "trust": TrustSettings(**trust | {"limits": Range(**trust["limits"])}),
                    "spread": SpreadSettings(**r2["spread"]),
                }
            ),
            "r3": HourlySettings(**raw["r3"]),
            "features": load_feature_settings(path.with_name(FEATURE_SETTINGS.name)),
            "tiers": load_cuts(path.with_name(TIER_CUTS.name)),
            "tier_level_decimals": profile.tier_level_decimals,
        }
    )
