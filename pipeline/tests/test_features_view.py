"""The view shows the history up to `as_of` and the plan after it, and holds nothing else."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.features.panel import Array, Panel, make_panel
from shelfsense_pipeline.features.view import NotKnownYetError, View, last_valid_discount
from shelfsense_pipeline.synthetic.generate import Dataset

FIRST_DAY = date(2024, 3, 28)
AS_OF_DATES = [FIRST_DAY + timedelta(days=days) for days in (0, 40, 89)]
FUTURE = 9999


@pytest.fixture(scope="module")
def panel(tiny: Dataset) -> Panel:
    return make_panel(tiny.train.lazy(), tiny.train.lazy())


@pytest.mark.parametrize("as_of", AS_OF_DATES)
def test_the_history_ends_on_as_of(panel: Panel, as_of: date) -> None:
    view = View(panel, as_of, 7)
    known = (as_of - FIRST_DAY).days + 1

    assert view.days_known == known
    for name, values in panel.history.values.items():
        assert np.array_equal(
            view.history(name), values[:, :known], equal_nan=name == "discount"
        ), name


def test_the_plan_starts_the_day_after_as_of(panel: Panel) -> None:
    view = View(panel, AS_OF_DATES[1], 7)

    for name in ("activity_flag", "non_working_day"):
        assert np.array_equal(view.plan(name), panel.plan.values[name][:, 41:48])


@pytest.mark.parametrize(
    "name",
    [
        "sale_amount",
        "hours_sale",
        "stock_hour6_22_cnt",
        "hours_stock_status",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
        "discount_was_zero",
    ],
)
def test_the_plan_refuses_everything_that_is_not_planned(panel: Panel, name: str) -> None:
    with pytest.raises(NotKnownYetError, match=f"{name} is not known for days after as_of"):
        View(panel, AS_OF_DATES[1], 7).plan(name)


def test_no_later_value_exists_anywhere_inside_the_view(tiny: Dataset) -> None:
    """Mark every value after `as_of`, and every plan value after the 7 days, then search."""
    as_of = AS_OF_DATES[1]
    day = pl.col("dt").str.to_date()
    hours = pl.lit([FUTURE] * 24)

    def mark(rows: pl.DataFrame, after: date) -> pl.LazyFrame:
        return rows.lazy().with_columns(
            pl.when(day > after)
            .then(hours if isinstance(dtype, pl.List) else pl.lit(FUTURE))
            .otherwise(pl.col(name))
            .cast(dtype)
            .alias(name)
            for name, dtype in rows.schema.items()
            if name not in ("store_id", "product_id", "dt", "discount")
        )

    view = View(
        make_panel(mark(tiny.train, as_of), mark(tiny.train, as_of + timedelta(days=7))), as_of, 7
    )

    held = [getattr(view, name) for name in View.__slots__]
    assert [type(value) for value in held] == [dict, dict, date, int]
    for values in (*held[0].values(), *held[1].values()):
        assert values.base is None, "a slice would keep the whole table alive"
        assert not (values == FUTURE).any()


def test_a_feature_cannot_change_what_the_next_one_sees(panel: Panel) -> None:
    view = View(panel, AS_OF_DATES[1], 7)

    for values in (view.history("sale_amount"), view.plan("discount")):
        with pytest.raises(ValueError, match="read-only"):
            values[0, 0] = 1


def test_days_beyond_the_plan_are_missing(panel: Panel) -> None:
    plan = View(panel, FIRST_DAY + timedelta(days=87), 7).plan("discount")

    assert plan.shape[1] == 7
    assert not np.isnan(plan[:, :2]).any()
    assert np.isnan(plan[:, 2:]).all()


@pytest.mark.parametrize("days", [-1, 90])
def test_as_of_must_be_inside_the_history(panel: Panel, days: int) -> None:
    with pytest.raises(ValueError, match="outside the history"):
        View(panel, FIRST_DAY + timedelta(days=days), 7)


def test_the_last_valid_discount_skips_missing_days() -> None:
    missing = np.nan
    discount = np.array([[0.5, 0.8, missing], [0.7, missing, 0.9], [missing] * 3], dtype=np.float32)

    assert np.array_equal(
        last_valid_discount(discount), np.array([0.8, 0.9, 1.0], dtype=np.float32)
    )


def test_a_planned_zero_looks_exactly_like_the_last_valid_discount(tiny: Dataset) -> None:
    as_of = AS_OF_DATES[1]
    target = pl.col("dt").str.to_date() == as_of + timedelta(days=3)
    before = pl.col("dt").str.to_date() <= as_of
    rows = tiny.train.with_columns(discount=pl.when(before).then(0.6).otherwise(0.9))

    def discount_with(value: float) -> Array:
        changed = rows.with_columns(
            discount=pl.when(target).then(value).otherwise(pl.col("discount"))
        )
        return View(make_panel(changed.lazy(), changed.lazy()), as_of, 7).plan("discount")

    assert np.array_equal(discount_with(0), discount_with(0.6))
    assert np.array_equal(
        discount_with(0)[0], np.array([0.9, 0.9, 0.6, 0.9, 0.9, 0.9, 0.9], dtype=np.float32)
    )
