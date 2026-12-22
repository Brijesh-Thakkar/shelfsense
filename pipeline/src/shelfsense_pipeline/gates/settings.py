"""Typed science gates, read from `config/gates.yaml`."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

GATE_SETTINGS: Final = Path("config/gates.yaml")


@dataclass(frozen=True, slots=True)
class GateG2:
    rule: str
    beats: Sequence[str]
    confidence: float
    largest_wpe: float


@dataclass(frozen=True, slots=True)
class Bootstrap:
    resamples: int
    seed: int
    minimum_stores: int


@dataclass(frozen=True, slots=True)
class GateSettings:
    g2: GateG2
    bootstrap: Bootstrap


def load_gate_settings(path: Path) -> GateSettings:
    """Read the gates. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return GateSettings(
        **raw | {"g2": GateG2(**raw["g2"]), "bootstrap": Bootstrap(**raw["bootstrap"])}
    )
