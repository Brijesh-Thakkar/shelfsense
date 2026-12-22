"""TEST-2 and DATA-6: features cannot use the future, and the kit catches code that does."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from leakage_kit import (
    PLAN_ON_TARGET,
    Tables,
    find_leaks,
)
from shelfsense_pipeline.features.build import build_features
from shelfsense_pipeline.features.panel import SERIES, make_panel
from shelfsense_pipeline.features.settings import load_feature_settings
from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.generate import generate

CONFIG = Path(__file__).parents[1] / "config"
SETTINGS = load_feature_settings(CONFIG / "features.yaml")
FIRST_DAY = date(2024, 3, 28)
# Too early for the long windows, in the middle, and as late as the kit can go.
AS_OF_DATES = [FIRST_DAY + timedelta(days=days) for days in (6, 45, 81)]
PLAN_FEATURES = set(SETTINGS.features["plan"])
SEED = 7

row_day = pl.col("dt").str.to_date()
TARGET = pl.col("as_of") + pl.duration(days="horizon")


@pytest.fixture(scope="module")
def rows() -> pl.DataFrame:
    """Synthetic rows. One series always has discount 0, and one has it on every `as_of`."""
    config = load_config(CONFIG / "synthetic.yaml", "tiny")
    train = generate(config, np.random.default_rng(config.seed)).train
    first, second = train.select(SERIES).unique(maintain_order=True).rows()[:2]
    key = pl.struct(SERIES)
    always = key == pl.lit(dict(zip(SERIES, first, strict=True)))
    sometimes = (key == pl.lit(dict(zip(SERIES, second, strict=True)))) & row_day.is_in(AS_OF_DATES)
    return train.with_columns(
        discount=pl.when(always | sometimes).then(0.0).otherwise(pl.col("discount"))
    )


def features(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
    panel = make_panel(tables.history.lazy(), tables.plan.lazy())
    return build_features(panel, requests, SETTINGS)


def test_no_feature_uses_the_future(rows: pl.DataFrame) -> None:
    assert find_leaks(features, rows, AS_OF_DATES, plan_outputs=PLAN_FEATURES, seed=SEED) == []


def test_each_plan_feature_follows_the_plan(rows: pl.DataFrame) -> None:
    """Without permission, all four are reported. So the change of plan does reach the features."""
    leaks = find_leaks(features, rows, AS_OF_DATES, seed=SEED)

    assert {leak.check for leak in leaks} == {PLAN_ON_TARGET}
    assert {name for leak in leaks for name in leak.columns} == PLAN_FEATURES


def test_the_kit_refuses_a_date_it_cannot_fully_check(rows: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="is too late"):
        find_leaks(features, rows, [FIRST_DAY + timedelta(days=82)], seed=SEED)


def test_the_kit_refuses_a_change_that_does_nothing(rows: pl.DataFrame) -> None:
    still = rows.with_columns(discount=pl.lit(0.0))

    with pytest.raises(ValueError, match="the change did nothing"):
        find_leaks(features, still, AS_OF_DATES, seed=SEED)
