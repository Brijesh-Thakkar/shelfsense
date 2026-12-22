"""Training rows: one per series and target day, with a fair random horizon (FC-2)."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.features.panel import Panel, make_panel
from shelfsense_pipeline.features.requests import training_requests
from shelfsense_pipeline.features.settings import load_feature_settings
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_feature_settings(Path(__file__).parents[2] / "config" / "features.yaml")


@pytest.fixture(scope="module")
def panel(tiny: Dataset) -> Panel:
    return make_panel(tiny.train.lazy(), tiny.train.lazy())


def test_each_series_and_target_day_comes_once(panel: Panel) -> None:
    found = training_requests(panel, SETTINGS).with_columns(
        target=pl.col("as_of") + pl.duration(days="horizon")
    )

    assert found.height == panel.history.series.height * 77
    assert found.select("store_id", "product_id", "target").is_unique().all()
    assert (found["target"].min(), found["target"].max()) == (date(2024, 4, 10), date(2024, 6, 25))
    assert found["as_of"].min() == date(2024, 4, 3), "day 7, so there are 7 days of history"


def test_every_horizon_is_about_equally_common_from_the_first_day(panel: Panel) -> None:
    counts = training_requests(panel, SETTINGS)["horizon"].value_counts()

    assert sorted(counts["horizon"].to_list()) == list(range(1, 8))
    expected = panel.history.series.height * 77 / 7
    assert counts["count"].is_between(0.7 * expected, 1.3 * expected).all()


def test_the_seed_fixes_the_horizons(panel: Panel) -> None:
    assert training_requests(panel, SETTINGS).equals(training_requests(panel, SETTINGS))


def test_too_short_a_history_is_an_error(tiny: Dataset) -> None:
    rows = tiny.train.lazy().filter(pl.col("dt") < "2024-04-10")

    with pytest.raises(ValueError, match="13 days are too few"):
        training_requests(make_panel(rows, rows), SETTINGS)
