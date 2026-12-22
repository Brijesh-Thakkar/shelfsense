"""Typed settings, read from `config/data.yaml`."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import yaml

from shelfsense_pipeline.dataset.manifest import SPLITS, Split
from shelfsense_pipeline.schema import SALES_SCHEMA

SETTINGS: Final = Path("config/data.yaml")


@dataclass(frozen=True, slots=True)
class DownloadSettings:
    timeout_seconds: float
    chunk_bytes: int


@dataclass(frozen=True, slots=True)
class Range:
    min: float
    max: float = float("inf")


@dataclass(frozen=True, slots=True)
class Counts:
    series: int
    cities: int
    stores: int
    products: int


@dataclass(frozen=True, slots=True)
class Period:
    first_day: date
    last_day: date

    def days(self) -> list[str]:
        """Every day, both ends included, written like the `dt` column."""
        length = (self.last_day - self.first_day).days + 1
        return [(self.first_day + timedelta(days=day)).isoformat() for day in range(length)]


@dataclass(frozen=True, slots=True)
class ValidationSettings:
    max_examples: int
    sum_tolerance: float
    ranges: Mapping[str, Range]
    counts: Counts
    periods: Mapping[Split, Period]


@dataclass(frozen=True, slots=True)
class Settings:
    download: DownloadSettings
    validation: ValidationSettings


def load_settings(path: Path) -> Settings:
    """Read the settings. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    validation = raw["validation"]
    if unknown := validation["ranges"].keys() - SALES_SCHEMA.keys():
        raise ValueError(f"ranges: no such column: {', '.join(sorted(unknown))}")
    return Settings(
        download=DownloadSettings(**raw["download"]),
        validation=ValidationSettings(
            **validation
            | {
                "ranges": {name: Range(**limits) for name, limits in validation["ranges"].items()},
                "counts": Counts(**validation["counts"]),
                "periods": {split: Period(**validation["periods"][split]) for split in SPLITS},
            }
        ),
    )
