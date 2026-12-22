"""Typed settings, read from `config/synthetic.yaml`."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class SizeConfig:
    cities: int
    stores: int
    products: int
    min_products: int
    max_products: int


@dataclass(frozen=True, slots=True)
class CalendarConfig:
    first_day: date
    train_days: int
    eval_days: int
    weekday_holidays: Sequence[date]


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    seed: int
    size: SizeConfig
    calendar: CalendarConfig


def load_config(path: Path, size: str) -> SyntheticConfig:
    """Read the settings for one size. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sizes = raw["sizes"]
    if size not in sizes:
        raise ValueError(f"Unknown size {size!r}. Choose from: {', '.join(sizes)}")
    return SyntheticConfig(
        seed=raw["seed"],
        size=SizeConfig(**sizes[size]),
        calendar=CalendarConfig(**raw["calendar"]),
    )
