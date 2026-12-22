"""One build of many requests equals many small builds, and bad requests are refused."""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from shelfsense_pipeline.features.build import build_features
from shelfsense_pipeline.features.panel import Panel, make_panel
from shelfsense_pipeline.features.settings import load_feature_settings
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_feature_settings(Path(__file__).parents[2] / "config" / "features.yaml")
FIRST_DAY = date(2024, 3, 28)


@pytest.fixture(scope="module")
def panel(tiny: Dataset) -> Panel:
    return make_panel(tiny.train.lazy(), tiny.train.lazy())


@pytest.fixture(scope="module")
def requests(panel: Panel) -> pl.DataFrame:
    """Every series, `as_of` date and horizon with a target day in the data, in random order."""
    dates = pl.DataFrame({"as_of": [FIRST_DAY + timedelta(days=day) for day in range(89)]})
    every = panel.history.series.join(dates, how="cross").join(
        pl.DataFrame({"horizon": range(1, 8)}), how="cross"
    )
    in_data = pl.col("as_of") + pl.duration(days="horizon") < FIRST_DAY + timedelta(days=90)
    return every.filter(in_data).sample(fraction=1, shuffle=True, seed=5)


def test_a_big_build_equals_one_date_at_a_time_from_cut_tables(
    tiny: Dataset, panel: Panel, requests: pl.DataFrame
) -> None:
    """The small builds get tables without any later day, so they cannot have seen one."""
    big = build_features(panel, requests, SETTINGS)

    assert big.select(requests.columns).equals(requests.cast({"horizon": pl.Int32}))
    for (as_of,), asked in big.group_by("as_of", maintain_order=True):
        assert isinstance(as_of, date)
        history = tiny.train.lazy().filter(pl.col("dt") <= as_of.isoformat())
        plan = tiny.train.lazy().filter(pl.col("dt") > as_of.isoformat())
        small = build_features(make_panel(history, plan), asked, SETTINGS)
        assert_frame_equal(small, asked, check_exact=True)


def test_one_request_gets_the_same_values_as_in_a_crowd(
    panel: Panel, requests: pl.DataFrame
) -> None:
    big = build_features(panel, requests, SETTINGS)

    for place in range(0, requests.height, 997):
        alone = build_features(panel, requests[place : place + 1], SETTINGS)
        assert_frame_equal(alone, big[place : place + 1], check_exact=True)


def test_every_listed_feature_is_built_with_32_bits(panel: Panel, requests: pl.DataFrame) -> None:
    found = build_features(panel, requests[:50], SETTINGS)

    assert found.columns == [*requests.columns, *SETTINGS.descriptions]
    assert {found[name].dtype for name in SETTINGS.descriptions} == {pl.Float32()}


def test_another_demand_column_changes_only_the_demand_features(
    tiny: Dataset, panel: Panel, requests: pl.DataFrame
) -> None:
    rows = tiny.train.lazy().with_columns(recovered=pl.col("sale_amount") * 2)
    doubled = make_panel(rows, rows)

    raw = build_features(panel, requests, SETTINGS)
    found = build_features(doubled, requests, SETTINGS, demand="recovered")

    for family, names in SETTINGS.features.items():
        factor = 2 if family in ("recent_levels", "group_levels") else 1
        for name in names:
            expected = raw[name].to_numpy() * factor
            assert np.allclose(found[name].to_numpy(), expected, equal_nan=True), name


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"horizon": 0}, "horizon must be from 1 to 7"),
        ({"horizon": 8}, "horizon must be from 1 to 7"),
        ({"store_id": -1}, "1 requests are for a series that is not in the data"),
        ({"as_of": FIRST_DAY + timedelta(days=89)}, "1 requests have a target day that is not in"),
        ({"as_of": FIRST_DAY - timedelta(days=1), "horizon": 1}, "outside the history"),
        ({"horizon": None}, "empty or have missing values"),
    ],
)
def test_a_bad_request_is_refused(
    panel: Panel, requests: pl.DataFrame, change: dict[str, object], problem: str
) -> None:
    bad = requests[:1].with_columns(pl.lit(value).alias(name) for name, value in change.items())

    with pytest.raises(ValueError, match=problem):
        build_features(panel, bad, SETTINGS)


def test_a_feature_missing_from_the_list_is_an_error(panel: Panel, requests: pl.DataFrame) -> None:
    listed = {**SETTINGS.features, "calendar": {"days_ahead": "text"}}

    with pytest.raises(ValueError, match=r"calendar and its list .* \['target_weekday'\]"):
        build_features(panel, requests[:1], replace(SETTINGS, features=listed))
