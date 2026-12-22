"""The Parquet files must hold exactly what was generated."""

from pathlib import Path

import polars as pl
from shelfsense_pipeline.schema import SALES_SCHEMA
from shelfsense_pipeline.synthetic.generate import Dataset
from shelfsense_pipeline.synthetic.tables import TRUE_DEMAND_SCHEMA


def test_the_files_keep_every_value_and_type(tiny: Dataset, tiny_folder: Path) -> None:
    files = {path.name: pl.read_parquet(path) for path in tiny_folder.iterdir()}

    assert set(files) == {"train.parquet", "eval.parquet", "true_demand.parquet"}
    assert files["train.parquet"].schema == SALES_SCHEMA
    assert files["eval.parquet"].schema == SALES_SCHEMA
    assert files["true_demand.parquet"].schema == TRUE_DEMAND_SCHEMA
    assert files["train.parquet"].equals(tiny.train)
    assert files["eval.parquet"].equals(tiny.eval)
    assert files["true_demand.parquet"].equals(tiny.true_demand)
