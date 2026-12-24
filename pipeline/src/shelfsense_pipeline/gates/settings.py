"""Typed science gates, read from `config/gates.yaml`."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

from shelfsense_pipeline.dataset.settings import Range

GATE_SETTINGS: Final = Path("config/gates.yaml")


@dataclass(frozen=True, slots=True)
class GateG2:
    rule: str
    beats: Sequence[str]
    confidence: float
    largest_wpe: float


@dataclass(frozen=True, slots=True)
class GateG3:
    """The gate of the PRD, on days with no flag in all 24 hours, each counted once."""

    rule: str
    model: str
    beats: Sequence[str]
    confidence: float
    coverage: Range
    group_coverage: Range
    group_rows: int
    wpe: Range


@dataclass(frozen=True, slots=True)
class WeightSettings:
    """How much an in-stock day counts in the demand check. See docs/decisions/0025."""

    scale_of: Sequence[str]
    smallest_scale: float
    largest_weight: float

    def __post_init__(self) -> None:
        if not self.scale_of or self.smallest_scale <= 0 or self.largest_weight < 1:
            raise ValueError("weights need a scale above 0, and a cap of at least 1")


@dataclass(frozen=True, slots=True)
class DemandCheck:
    """The second check, on weighted in-stock days. It never replaces gate G3."""

    rule: str
    model: str
    beats: Sequence[str]
    confidence: float
    coverage: Range
    less_biased_than: str
    weights: WeightSettings


@dataclass(frozen=True, slots=True)
class Bootstrap:
    resamples: int
    seed: int
    minimum_stores: int


@dataclass(frozen=True, slots=True)
class GateSettings:
    g2: GateG2
    g3: GateG3
    demand_check: DemandCheck
    bootstrap: Bootstrap


def load_gate_settings(path: Path) -> GateSettings:
    """Read the gates. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    g3, check = raw["g3"], raw["demand_check"]
    return GateSettings(
        **raw
        | {
            "g2": GateG2(**raw["g2"]),
            "g3": GateG3(
                **g3 | {name: Range(**g3[name]) for name in ("coverage", "group_coverage", "wpe")}
            ),
            "demand_check": DemandCheck(
                **check
                | {
                    "coverage": Range(**check["coverage"]),
                    "weights": WeightSettings(**check["weights"]),
                }
            ),
            "bootstrap": Bootstrap(**raw["bootstrap"]),
        }
    )
