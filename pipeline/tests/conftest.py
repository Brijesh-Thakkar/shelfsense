"""Fixtures shared by the pipeline tests."""

from pathlib import Path

import numpy as np
import pytest
from shelfsense_pipeline.synthetic.config import SyntheticConfig, load_config
from shelfsense_pipeline.synthetic.files import write_dataset
from shelfsense_pipeline.synthetic.generate import Dataset, generate

SYNTHETIC_CONFIG = Path(__file__).parents[2] / "config" / "synthetic.yaml"


@pytest.fixture(scope="session")
def tiny_config() -> SyntheticConfig:
    return load_config(SYNTHETIC_CONFIG, "tiny")


@pytest.fixture(scope="session")
def tiny(tiny_config: SyntheticConfig) -> Dataset:
    return generate(tiny_config, np.random.default_rng(tiny_config.seed))


@pytest.fixture(scope="session")
def tiny_folder(tiny: Dataset, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The `tiny` Parquet files. Tests share this folder, so they must only read it."""
    folder = tmp_path_factory.mktemp("synthetic") / "tiny"
    write_dataset(tiny, folder)
    return folder
