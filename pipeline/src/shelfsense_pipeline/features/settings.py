"""Typed settings, read from `config/features.yaml`."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

FEATURE_SETTINGS: Final = Path("config/features.yaml")


@dataclass(frozen=True, slots=True)
class FeatureSettings:
    max_features: int
    max_horizon: int
    min_history_days: int
    horizon_seed: int
    lag_days: Sequence[int]
    same_weekday_weeks: Sequence[int]
    mean_windows: Sequence[int]
    spread_windows: Sequence[int]
    trend_windows: Sequence[Sequence[int]]
    stockout_windows: Sequence[int]
    zero_discount_windows: Sequence[int]
    discount_level_window: int
    weather_window: int
    group_windows: Sequence[int]
    groups: Mapping[str, str]
    features: Mapping[str, Mapping[str, str]]

    @property
    def descriptions(self) -> Mapping[str, str]:
        """What each feature is, in the order of the output columns."""
        return {name: text for family in self.features.values() for name, text in family.items()}


def load_feature_settings(path: Path) -> FeatureSettings:
    """Read the settings. A bad list, or a missing or misspelt setting, is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = FeatureSettings(**raw)
    listed = sum(len(family) for family in settings.features.values())
    if listed != len(settings.descriptions):
        raise ValueError("a feature is listed in two families")
    if listed > settings.max_features:
        raise ValueError(f"{listed} features are listed, but at most {settings.max_features} fit")
    for name, text in settings.descriptions.items():
        if len((text or "").strip().splitlines()) != 1:
            raise ValueError(f"{name} needs a description of one line")
    return settings
