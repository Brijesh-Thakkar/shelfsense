"""The random part of the pretend stock, and that it does not depend on later days."""

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.judge.base_level import base_levels
from shelfsense_pipeline.judge.days import read_days
from shelfsense_pipeline.judge.pretend_stock import draw_by_day, pretend_stock
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_judge_settings(Path(__file__).parents[2] / "config" / "judge.yaml").pretend_stock
FIRST, MIDDLE, LAST = date(2024, 5, 9), date(2024, 5, 15), date(2024, 5, 28)


def test_the_stock_is_the_base_level_times_a_log_normal_factor(tiny: Dataset) -> None:
    rows = tiny.train.lazy()
    stock = pretend_stock(rows, read_days(rows, FIRST, LAST), SETTINGS)
    base = base_levels(rows, FIRST, LAST, SETTINGS.days_before)["base"].to_numpy()

    known = base > 0
    logs = np.log(stock[known] / base[known])
    assert known.sum() > 100
    assert np.isnan(stock[~known]).all()
    assert logs.mean() == pytest.approx(SETTINGS.factor.center, abs=0.1)
    assert logs.std() == pytest.approx(SETTINGS.factor.spread, abs=0.1)


def test_a_day_keeps_its_stock_when_later_days_are_missing(tiny: Dataset) -> None:
    rows = tiny.train.lazy()
    everything = pretend_stock(rows, read_days(rows, FIRST, LAST), SETTINGS)
    early = pretend_stock(rows, read_days(rows, FIRST, MIDDLE), SETTINGS)

    assert np.array_equal(everything[: len(early)], early, equal_nan=True)


def test_days_get_different_numbers() -> None:
    rows = pl.DataFrame({"dt": ["2024-05-09"] * 3 + ["2024-05-10"] * 3})

    draws = draw_by_day(rows, 1, lambda rng, size: rng.random(size))

    assert len(np.unique(draws)) == 6
