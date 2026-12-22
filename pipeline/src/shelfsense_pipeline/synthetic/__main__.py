"""Command line: python -m shelfsense_pipeline.synthetic --size small --out .cache/synthetic"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.files import write_dataset
from shelfsense_pipeline.synthetic.generate import generate
from shelfsense_pipeline.synthetic.summary import example_day, summarise


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.synthetic",
        description="Build the synthetic dataset. It is for tests, never for results.",
    )
    parser.add_argument("--size", required=True, help="a size named in the settings file")
    parser.add_argument("--out", required=True, type=Path, help="folder for the Parquet files")
    parser.add_argument("--config", type=Path, default=Path("config/synthetic.yaml"))
    options = parser.parse_args(arguments)

    try:
        config = load_config(options.config, options.size)
    except (OSError, ValueError) as problem:
        parser.error(str(problem))
    dataset = generate(config, np.random.default_rng(config.seed))
    write_dataset(dataset, options.out)

    print(f"Wrote {options.size} synthetic data to {options.out}. For tests only, not a result.")
    print(f"  eval rows: {dataset.eval.height}")
    for name, value in summarise(dataset.train).items():
        shown = value if name == "rows" else f"{value:.1%}"
        print(f"  train {name.replace('_', ' ')}: {shown}")
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True):
        print(example_day(dataset))


if __name__ == "__main__":
    main()
