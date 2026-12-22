"""Fixtures shared by the pipeline tests."""

from pathlib import Path

import numpy as np
import pytest
from shelfsense_pipeline.synthetic.config import SyntheticConfig, load_config
from shelfsense_pipeline.synthetic.generate import Dataset, generate

SYNTHETIC_CONFIG = Path(__file__).parents[2] / "config" / "synthetic.yaml"


@pytest.fixture(scope="session")
def tiny_config() -> SyntheticConfig:
    return load_config(SYNTHETIC_CONFIG, "tiny")


@pytest.fixture(scope="session")
def tiny(tiny_config: SyntheticConfig) -> Dataset:
    return generate(tiny_config, np.random.default_rng(tiny_config.seed))
