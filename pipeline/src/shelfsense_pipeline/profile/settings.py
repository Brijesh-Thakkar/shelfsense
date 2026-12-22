"""Typed settings, read from `config/profile.yaml`."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import yaml

PROFILE_SETTINGS: Final = Path("config/profile.yaml")

type Unit = Literal["", "%"]


def in_unit(measured: float, unit: Unit) -> float:
    """Shares are measured from 0 to 1, and published as percentages."""
    return measured * 100 if unit == "%" else measured


@dataclass(frozen=True, slots=True)
class Rounded:
    """A number published to a fixed number of decimals."""

    value: float
    decimals: int
    unit: Unit = ""

    def matches(self, measured: float) -> bool:
        return round(in_unit(measured, self.unit), self.decimals) == self.value

    def __str__(self) -> str:
        return f"{self.value:.{self.decimals}f}{self.unit}"


@dataclass(frozen=True, slots=True)
class Between:
    """A number published only as "about", with the range we accept."""

    low: float
    high: float
    unit: Unit = ""

    def matches(self, measured: float) -> bool:
        return self.low <= in_unit(measured, self.unit) <= self.high

    def __str__(self) -> str:
        return f"{self.low} to {self.high}{self.unit}"


type Published = Rounded | Between


@dataclass(frozen=True, slots=True)
class DaySpan:
    """Days counted from 1, both ends included."""

    first: int
    last: int

    def of(self, days: Sequence[str]) -> Sequence[str]:
        """The dates of this span, when `days` starts at day 1."""
        return days[self.first - 1 : self.last]


@dataclass(frozen=True, slots=True)
class ProfileSettings:
    published: Mapping[str, Published]
    first_week: DaySpan
    last_week: DaySpan
    validation_folds: Sequence[DaySpan]
    flag_check_min_rows: int
    tier_days: DaySpan
    tier_level_decimals: int
    sales_steps: Sequence[float]
    discount_bands: Sequence[float]
    synthetic_size: str
    largest_differences: int
    widespread_share: float


def read_published(raw: dict[str, Any]) -> Published:
    return Rounded(**raw) if "value" in raw else Between(**raw)


def load_profile_settings(path: Path) -> ProfileSettings:
    """Read the settings. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ProfileSettings(
        **raw
        | {
            "published": {name: read_published(fact) for name, fact in raw["published"].items()},
            "first_week": DaySpan(**raw["first_week"]),
            "last_week": DaySpan(**raw["last_week"]),
            "tier_days": DaySpan(**raw["tier_days"]),
            "validation_folds": [DaySpan(**fold) for fold in raw["validation_folds"]],
        }
    )
