"""Typed settings, read from `config/data.yaml`."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

SETTINGS: Final = Path("config/data.yaml")


@dataclass(frozen=True, slots=True)
class DownloadSettings:
    timeout_seconds: float
    chunk_bytes: int


@dataclass(frozen=True, slots=True)
class Settings:
    download: DownloadSettings


def load_settings(path: Path) -> Settings:
    """Read the settings. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings(download=DownloadSettings(**raw["download"]))
