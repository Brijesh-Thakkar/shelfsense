"""Fixtures shared by the pipeline tests."""

from pathlib import Path

import pytest
from shelfsense_pipeline.synthetic.config import SyntheticConfig, load_config

SYNTHETIC_CONFIG = Path(__file__).parents[2] / "config" / "synthetic.yaml"


@pytest.fixture(scope="session")
def tiny_config() -> SyntheticConfig:
    return load_config(SYNTHETIC_CONFIG, "tiny")
