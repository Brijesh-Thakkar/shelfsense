"""The finished `tiny` dataset must follow every rule of the real files."""

from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.schema import OUT_OF_STOCK, SALES_SCHEMA
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.demand import draw_quantiles
from shelfsense_pipeline.synthetic.generate import Dataset, generate
from shelfsense_pipeline.synthetic.summary import summarise
from shelfsense_pipeline.synthetic.types import Floats


def test_sales_files_have_exactly_the_real_schema(tiny: Dataset) -> None:
    # Equal schemas also prove that no extra column reveals true demand.
    assert tiny.train.schema == SALES_SCHEMA
    assert tiny.eval.schema == SALES_SCHEMA
    assert list(tiny.train.schema) == list(SALES_SCHEMA)


def test_stockouts_are_about_as_common_as_in_the_real_files(tiny: Dataset) -> None:
    shares = summarise(tiny.train)

    # Wide on purpose: these are targets for realism, not results.
    assert 0.15 < shares["hours_out_of_stock"] < 0.25
    assert 0.35 < shares["days_with_a_stockout"] < 0.55
    assert 0 < shares["days_out_all_day"] < 0.1
    assert 0.8 < shares["partly_out_days_still_out_at_closing"] < 1
    assert 0.01 < shares["flagged_hours_with_a_sale"] < 0.05


def test_every_series_has_every_day_once_with_nothing_missing(tiny: Dataset) -> None:
    for sales, first, last, length in (
        (tiny.train, date(2024, 3, 28), date(2024, 6, 25), 90),
        (tiny.eval, date(2024, 6, 26), date(2024, 7, 2), 7),
    ):
        expected_days = [day.isoformat() for day in pl.date_range(first, last, eager=True)]
        per_series = sales.group_by("store_id", "product_id").agg(pl.col("dt").sort())

        assert len(expected_days) == length
        assert all(days.to_list() == expected_days for days in per_series["dt"])
        assert sum(sales.null_count().row(0)) == 0
        assert set(sales["hours_sale"].list.len()) == {24}
        assert set(sales["hours_stock_status"].list.len()) == {24}

    keys = ["store_id", "product_id"]
    assert (
        tiny.train.select(keys)
        .unique()
        .sort(keys)
        .equals(tiny.eval.select(keys).unique().sort(keys))
    )


def hourly(table: pl.DataFrame, column: str) -> Floats:
    """The hourly lists as an array with 24 columns."""
    return np.array(table[column].to_list(), dtype=np.float64)


def test_daily_columns_agree_with_the_hourly_ones(tiny: Dataset) -> None:
    sales = pl.concat([tiny.train, tiny.eval])
    status = hourly(sales, "hours_stock_status")

    assert sales["sale_amount"].to_numpy() == pytest.approx(hourly(sales, "hours_sale").sum(axis=1))
    assert set(np.unique(status)) == {0, 1}
    counted = (status[:, 6:22] == OUT_OF_STOCK).sum(axis=1)
    assert (sales["stock_hour6_22_cnt"].to_numpy() == counted).all()


def test_sales_are_almost_always_multiples_of_a_tenth(tiny: Dataset) -> None:
    amounts = hourly(tiny.train, "hours_sale")
    tenths = amounts[amounts > 0] * 10

    assert amounts.min() == 0
    assert 0.95 < np.isclose(tenths, tenths.round()).mean() < 1


def test_sales_never_exceed_demand_except_in_a_leak(tiny: Dataset) -> None:
    sales = pl.concat([tiny.train, tiny.eval]).join(
        tiny.true_demand, on=["store_id", "product_id", "dt"], validate="1:1"
    )
    sold, wanted = hourly(sales, "hours_sale"), hourly(sales, "hours_demand")
    flagged = hourly(sales, "hours_stock_status") == OUT_OF_STOCK
    never_out = ~flagged.any(axis=1)

    assert sales.height == tiny.true_demand.height
    assert (sold[~flagged] <= wanted[~flagged]).all()
    assert never_out.any()
    assert (sold[never_out] == wanted[never_out]).all()
    assert wanted.sum() > sold.sum()
    assert sales["demand_amount"].to_numpy() == pytest.approx(wanted.sum(axis=1))


def test_the_hour_before_a_stockout_has_the_last_real_sale(tiny: Dataset) -> None:
    sold = hourly(tiny.train, "hours_sale")
    flagged = hourly(tiny.train, "hours_stock_status") == OUT_OF_STOCK

    # The item ran out during the hour before, so something was sold in it.
    starts = flagged[:, 1:] & ~flagged[:, :-1]
    assert starts.any()
    assert (sold[:, :-1][starts] > 0).all()


def test_the_day_columns_look_like_the_real_ones(tiny: Dataset) -> None:
    sales = pl.concat([tiny.train, tiny.eval])
    weather = ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
    weekend = sales.filter(pl.col("dt").str.to_date().dt.weekday() >= 6)
    discount = sales["discount"].to_numpy()

    cities_and_days = sales.select("city_id", "dt").unique().height
    assert sales.select("city_id", "dt", *weather).unique().height == cities_and_days
    assert set(weekend["holiday_flag"]) == {1}
    assert set(sales["holiday_flag"]) == {0, 1}
    assert set(sales["activity_flag"]) == {0, 1}
    assert 0 < (discount == 0).mean() < 0.02
    assert 0 < (discount > 1).mean() < 0.02


def test_true_demand_grows_over_the_training_days(tiny: Dataset) -> None:
    daily = tiny.true_demand.group_by("dt").agg(pl.col("demand_amount").sum()).sort("dt")
    demand = daily["demand_amount"].to_numpy()

    # Four whole weeks at each end, so the weekly pattern cancels out.
    assert demand[62:90].mean() > 1.1 * demand[:28].mean()


def test_the_seed_decides_everything(tiny: Dataset, tiny_config: SyntheticConfig) -> None:
    same = generate(tiny_config, np.random.default_rng(tiny_config.seed))
    other = generate(tiny_config, np.random.default_rng(tiny_config.seed + 1))

    for name in ("train", "eval", "true_demand"):
        table: pl.DataFrame = getattr(tiny, name)
        assert table.equals(getattr(same, name))
        assert not table.equals(getattr(other, name))


def test_the_perfect_forecast_holds_the_right_share_of_days(
    tiny: Dataset, tiny_config: SyntheticConfig
) -> None:
    levels = [0.1, 0.5, 0.9]
    rng = np.random.default_rng(1)

    quantiles = draw_quantiles(
        tiny.expected.ravel(), levels, 200, tiny_config.demand, tiny_config.quantity, rng
    )

    demand = tiny.true_demand["demand_amount"].to_numpy()
    assert demand.mean() == pytest.approx(tiny.expected.mean(), rel=0.05)
    # Demand comes in steps, so a few days lie exactly on a quantile.
    below, at_most = demand[:, None] < quantiles, demand[:, None] <= quantiles
    assert (below.mean(axis=0) - 0.03 < levels).all()
    assert (at_most.mean(axis=0) + 0.03 > levels).all()


def test_stock_can_follow_the_busy_days(tiny: Dataset, tiny_config: SyntheticConfig) -> None:
    """Then busy days run out less often, and the same demand sells more."""
    stock = replace(tiny_config.stock, follows_busy_days=1)
    rng = np.random.default_rng(tiny_config.seed)

    other = generate(replace(tiny_config, stock=stock), rng)

    assert other.true_demand.equals(tiny.true_demand)

    def busy_days_out(data: Dataset) -> float:
        demand = data.true_demand["demand_amount"].to_numpy()[: tiny.expected.size]
        ratio = (demand / tiny.expected.ravel()).reshape(tiny.expected.shape)[:, :90]
        flagged = data.train["stock_hour6_22_cnt"].to_numpy() > 0
        return float(flagged[ratio.ravel() > 1.3].mean())

    assert busy_days_out(other) < busy_days_out(tiny) - 0.1
