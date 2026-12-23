"""M1 and B2: the same rows, features and settings, and only another demand."""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.forecast.data import DEMAND, Known, cut, forecast_panel
from shelfsense_pipeline.forecast.model import (
    forecast_options,
    make_lesson,
    pick_series,
    recover_demand,
)
from shelfsense_pipeline.forecast.quantiles import column
from shelfsense_pipeline.forecast.settings import ForecastSettings, load_forecast_settings
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.synthetic.generate import Dataset

REAL = load_forecast_settings(Path(__file__).parents[2] / "config" / "forecast.yaml")
CUTOFF = date(2024, 5, 7)
KEY = ["store_id", "product_id"]
COLUMNS = [column(level) for level in REAL.quantiles]


@pytest.fixture(scope="module")
def settings() -> ForecastSettings:
    """Small leaves, because the `tiny` data has few series."""
    parameters = {**REAL.model.parameters, "min_data_in_leaf": 5}
    return replace(
        REAL, model=replace(REAL.model, rounds=5, training_series=9, parameters=parameters)
    )


@pytest.fixture(scope="module")
def known(tiny: Dataset) -> Known:
    return cut(tiny.train.lazy(), tiny.train.lazy(), CUTOFF, 7)


@pytest.fixture(scope="module")
def recovered(known: Known, quick: RecoverySettings) -> pl.DataFrame:
    return recover_demand(known, quick)


def test_both_models_learn_from_the_same_rows(
    known: Known, recovered: pl.DataFrame, settings: ForecastSettings, quick: RecoverySettings
) -> None:
    b2 = make_lesson(forecast_panel(known), None, settings.model, quick.features)
    m1 = make_lesson(forecast_panel(known, recovered), recovered, settings.model, quick.features)

    assert b2.rows.equals(m1.rows)
    assert b2.rows.select(KEY).n_unique() == 9
    assert set(b2.rows["horizon"]) == set(range(1, 8))
    # FC-2: one row per series and target day, and none after the cutoff.
    days = b2.rows.with_columns(target=pl.col("as_of") + pl.duration(days="horizon"))
    assert days.select(*KEY, "target").is_unique().all()
    assert days["target"].max() == CUTOFF
    # Everything that is not about demand is equal.
    names = list(quick.features.descriptions)
    for name in ("plan_discount", "days_ahead", "stockout_hours_mean_7d", "precpt_last_day"):
        place = names.index(name)
        assert np.array_equal(b2.features[:, place], m1.features[:, place], equal_nan=True), name
    level = names.index("demand_mean_7d")
    assert (m1.features[:, level] >= b2.features[:, level]).all()
    assert (m1.features[:, level] > b2.features[:, level]).any()


def test_m1_learns_from_draws_and_b2_from_sales(
    known: Known, recovered: pl.DataFrame, settings: ForecastSettings, quick: RecoverySettings
) -> None:
    b2 = make_lesson(forecast_panel(known), None, settings.model, quick.features)
    m1 = make_lesson(forecast_panel(known, recovered), recovered, settings.model, quick.features)
    days = known.history.select(
        pl.col(KEY).cast(pl.Int32),
        target=pl.col("dt").str.to_date(),
        sales="sale_amount",
        flagged=pl.col("hours_stock_status").list.max() == 1,
    ).collect()
    rows = b2.rows.with_columns(
        target=pl.col("as_of") + pl.duration(days="horizon"),
        b2=pl.Series(b2.target),
        m1=pl.Series(m1.target),
    ).join(days, on=[*KEY, "target"], how="left", validate="1:1")
    rows = rows.join(
        recovered.rename({"dt": "target"}), on=[*KEY, "target"], how="left", validate="1:1"
    )

    assert np.allclose(rows["b2"], rows["sales"])
    in_stock, out = rows.filter(~pl.col("flagged")), rows.filter("flagged")
    assert in_stock.height > 20
    assert np.allclose(in_stock["m1"], in_stock["sales"])
    assert (out["m1"] >= out["sales"] - 1e-6).all()
    # A draw, and not the mean: the mean would make the ranges too narrow.
    assert out.select(pl.col("draws").list.contains(pl.col("m1"))).to_series().all()
    assert (out["m1"] - out["recovered"]).abs().max() > 0.1  # type: ignore[operator]


def test_the_forecasts_are_complete_and_in_order(
    known: Known, recovered: pl.DataFrame, settings: ForecastSettings, quick: RecoverySettings
) -> None:
    panel = forecast_panel(known, recovered)

    found = dict(forecast_options(panel, recovered, ["small", "large"], settings, quick.features))

    assert list(found) == ["small", "large"]
    for table in found.values():
        values = table.select(COLUMNS).to_numpy()
        # All series, also those that the model did not learn from.
        assert table.height == panel.history.series.height * 7
        assert table["as_of"].unique().to_list() == [CUTOFF]
        assert (np.diff(values, axis=1) >= 0).all()
        assert (values >= 0).all()
        assert (values[:, -1] > values[:, 0]).all()


def test_recovered_demand_of_other_days_is_refused(
    known: Known, recovered: pl.DataFrame, settings: ForecastSettings, quick: RecoverySettings
) -> None:
    panel = forecast_panel(known, recovered)
    short = recovered.filter(pl.col("dt") < CUTOFF - timedelta(days=3))

    with pytest.raises(ValueError, match="the same days as the history"):
        make_lesson(panel, short, settings.model, quick.features)
    assert DEMAND in panel.history.values


def test_the_training_series_are_a_fixed_sample() -> None:
    series = pl.DataFrame({"store_id": range(100), "product_id": range(100)})

    chosen = pick_series(series, replace(REAL.model, training_series=10))

    assert chosen.height == 10
    assert chosen["store_id"].is_sorted()
    assert chosen.equals(pick_series(series, replace(REAL.model, training_series=10, rounds=1)))
    assert not chosen.equals(
        pick_series(series, replace(REAL.model, training_series=10, series_seed=1))
    )
