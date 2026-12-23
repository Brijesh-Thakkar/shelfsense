"""Fixtures and helpers shared by the pipeline tests."""

import hashlib
import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.recovery.settings import RecoverySettings, load_recovery_settings
from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY, SALES_SCHEMA
from shelfsense_pipeline.synthetic.config import SyntheticConfig, load_config
from shelfsense_pipeline.synthetic.files import write_dataset
from shelfsense_pipeline.synthetic.generate import Dataset, generate

SYNTHETIC_CONFIG = Path(__file__).parents[2] / "config" / "synthetic.yaml"
REAL_MANIFEST = Path(__file__).parents[2] / "data" / "manifest.json"
RECOVERY_CONFIG = Path(__file__).parents[2] / "config" / "recovery.yaml"


type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]


@pytest.fixture(scope="session")
def day() -> DayMaker:
    """Make one row by hand: sales by hour, the flagged hours, and any other columns."""

    def make(
        sales: Mapping[int, float] | None = None, out: Collection[int] = (), **others: object
    ) -> dict[str, object]:
        hours = [(sales or {}).get(hour, 0.0) for hour in range(HOURS_PER_DAY)]
        flags = [int(hour in out) for hour in range(HOURS_PER_DAY)]
        plain = dict.fromkeys(SALES_SCHEMA, 1)
        return {
            **plain,
            "dt": "2024-03-28",
            "sale_amount": sum(hours),
            "hours_sale": hours,
            "stock_hour6_22_cnt": sum(flags[COUNTED_HOURS]),
            "hours_stock_status": flags,
            **others,
        }

    return make


@pytest.fixture(scope="session")
def table() -> TableMaker:
    """Put rows made by `day` into a table with the real types."""

    def make(*rows: dict[str, object]) -> pl.LazyFrame:
        return pl.LazyFrame(list(rows), schema=SALES_SCHEMA, strict=False)

    return make


@pytest.fixture(scope="session")
def quick() -> RecoverySettings:
    """The real settings with tiny models, for tests of the steps around a model."""
    real = load_recovery_settings(RECOVERY_CONFIG)
    expected = replace(real.r2.expected, rounds=5)
    return replace(real, r2=replace(real.r2, expected=expected), r3=replace(real.r3, rounds=5))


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
