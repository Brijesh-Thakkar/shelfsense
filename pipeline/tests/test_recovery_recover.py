"""What holds for the recovered table of every method, on synthetic data."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.recovery.method import RECOVERED
from shelfsense_pipeline.recovery.recover import METHODS, recover
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml")
CUTOFF = date(2024, 5, 28)


@pytest.mark.parametrize("method", METHODS)
def test_every_known_day_is_recovered_once_and_never_below_sales(
    tiny: Dataset, method: str
) -> None:
    recovered = recover(tiny.train.lazy(), CUTOFF, method, SETTINGS)

    known = tiny.train.filter(pl.col("dt") <= CUTOFF.isoformat())
    assert recovered.schema == RECOVERED
    assert recovered.height == known.height
    assert recovered["actual_sales"].sum() == pytest.approx(known["sale_amount"].sum())
    assert (recovered["recovered"] >= recovered["actual_sales"]).all()
    assert recovered["observed_share"].is_between(0, 1).all()
    in_full = recovered.filter(pl.col("observed_share") == 1)
    assert in_full.height > 0
    assert in_full["recovered"].equals(in_full["actual_sales"])


def test_r0_is_raw_sales(tiny: Dataset) -> None:
    recovered = recover(tiny.train.lazy(), CUTOFF, "r0", SETTINGS)

    assert recovered["recovered"].equals(recovered["actual_sales"])
    assert recovered["basis"].unique().to_list() == ["actual_sales"]
