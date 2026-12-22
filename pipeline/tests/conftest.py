"""Fixtures shared by the pipeline tests."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from shelfsense_pipeline.synthetic.config import SyntheticConfig, load_config
from shelfsense_pipeline.synthetic.files import write_dataset
from shelfsense_pipeline.synthetic.generate import Dataset, generate

SYNTHETIC_CONFIG = Path(__file__).parents[2] / "config" / "synthetic.yaml"
REAL_MANIFEST = Path(__file__).parents[2] / "data" / "manifest.json"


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


@pytest.fixture(scope="session")
def tiny_manifest(tiny: Dataset, tiny_folder: Path) -> Path:
    """A manifest that pins the `tiny` files, so commands can run on them without the network."""
    raw = json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
    for split, table in {"train": tiny.train, "eval": tiny.eval}.items():
        content = (tiny_folder / f"{split}.parquet").read_bytes()
        raw["files"][split] |= {
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "rows": table.height,
        }
    path = tiny_folder.parent / "manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path
