"""Typed settings, read from `config/judge.yaml`."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

from shelfsense_pipeline.dataset.settings import Range
from shelfsense_pipeline.profile.settings import DaySpan

JUDGE_SETTINGS: Final = Path("config/judge.yaml")


@dataclass(frozen=True, slots=True)
class Factor:
    """A log-normal number: the mean and the standard deviation of its logarithm."""

    center: float
    spread: float


@dataclass(frozen=True, slots=True)
class PretendStock:
    days_before: int
    factor: Factor
    seed: int


@dataclass(frozen=True, slots=True)
class FitSettings:
    days: DaySpan
    center: Range
    spread: Range
    step: float
    largest_gap: float


@dataclass(frozen=True, slots=True)
class RandomHours:
    missing_rate: float
    window_days: int
    shortest_block: int
    longest_block: int
    block_chance: float
    seed: int


@dataclass(frozen=True, slots=True)
class FullDays:
    share: float
    seed: int


@dataclass(frozen=True, slots=True)
class JudgeSettings:
    pretend_stock: PretendStock
    fit: FitSettings
    random_hours: RandomHours
    full_days: FullDays
    cutoffs: Mapping[str, Sequence[int]]
    hours_hidden_groups: Sequence[int]


def load_judge_settings(path: Path) -> JudgeSettings:
    """Read the settings. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    stock, fit = raw["pretend_stock"], raw["fit"]
    ranges = {name: Range(**fit[name]) for name in ("center", "spread")}
    return JudgeSettings(
        **raw
        | {
            "pretend_stock": PretendStock(**stock | {"factor": Factor(**stock["factor"])}),
            "fit": FitSettings(**fit | {"days": DaySpan(**fit["days"])} | ranges),
            "random_hours": RandomHours(**raw["random_hours"]),
            "full_days": FullDays(**raw["full_days"]),
        }
    )
