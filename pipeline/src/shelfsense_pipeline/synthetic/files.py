"""Save the dataset as Parquet, named like the real files."""

from pathlib import Path

from shelfsense_pipeline.synthetic.generate import Dataset


def write_dataset(dataset: Dataset, folder: Path) -> None:
    """Write `train`, `eval` and `true_demand`. Only tests and scoring may read the last one."""
    folder.mkdir(parents=True, exist_ok=True)
    dataset.train.write_parquet(folder / "train.parquet")
    dataset.eval.write_parquet(folder / "eval.parquet")
    dataset.true_demand.write_parquet(folder / "true_demand.parquet")
