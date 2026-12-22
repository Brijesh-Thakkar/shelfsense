"""TEST-2 and DATA-6: features cannot use the future, and the kit catches code that does."""

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from leakage_kit import (
    DELETED,
    PLAN_AFTER_TARGET,
    PLAN_ON_TARGET,
    SCRAMBLED,
    WEATHER_SCRAMBLED,
    ZERO_ON_TARGET,
    Subject,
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


# Below, deliberately leaky features. They exist only here.


def look_up(requests: pl.DataFrame, table: pl.DataFrame, day: pl.Expr, value: pl.Expr) -> pl.Series:
    """A value of the request's series on any day, however late."""
    days = table.select(*SERIES, day=row_day, leaky=value)
    asked = requests.with_columns(day=day)
    return asked.join(days, on=[*SERIES, "day"], how="left", maintain_order="left")["leaky"]


def sales_of_tomorrow(tables: Tables, requests: pl.DataFrame) -> pl.Series:
    tomorrow = pl.col("as_of") + pl.duration(days=1)
    return look_up(requests, tables.history, tomorrow, pl.col("sale_amount"))


def weather_of_the_target_day(tables: Tables, requests: pl.DataFrame) -> pl.Series:
    return look_up(requests, tables.history, TARGET, pl.col("avg_temperature"))


def category_average_over_all_days(tables: Tables, requests: pl.DataFrame) -> pl.Series:
    average = pl.col("sale_amount").mean().over("first_category_id")
    return look_up(
        requests, tables.history.with_columns(average=average), pl.lit(FIRST_DAY), pl.col("average")
    )


def discount_zero_on_the_target_day(tables: Tables, requests: pl.DataFrame) -> pl.Series:
    return look_up(requests, tables.plan, TARGET, (pl.col("discount") == 0).cast(pl.Int8))


@pytest.mark.parametrize(
    ("leaky", "caught_by"),
    [
        (sales_of_tomorrow, {SCRAMBLED, DELETED}),
        (weather_of_the_target_day, {SCRAMBLED, DELETED, WEATHER_SCRAMBLED}),
        (category_average_over_all_days, {SCRAMBLED, DELETED}),
        # Even when it is wrongly declared as a plan feature.
        (discount_zero_on_the_target_day, {ZERO_ON_TARGET}),
    ],
)
def test_a_leaky_feature_is_caught(
    rows: pl.DataFrame,
    leaky: Callable[[Tables, pl.DataFrame], pl.Series],
    caught_by: set[str],
) -> None:
    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        return features(tables, requests).with_columns(leaky(tables, requests).alias("leaky"))

    leaks = find_leaks(
        subject, rows, AS_OF_DATES, plan_outputs=PLAN_FEATURES | {"leaky"}, seed=SEED
    )

    print(f"{leaky.__name__} was caught by: {', '.join(sorted({leak.check for leak in leaks}))}")
    assert {leak.check for leak in leaks} == caught_by
    assert {leak.as_of for leak in leaks} == set(AS_OF_DATES)
    assert {leak.columns for leak in leaks} == {frozenset({"leaky"})}, "the real features are clean"


def test_a_feature_that_uses_the_plan_after_the_target_day_is_caught(rows: pl.DataFrame) -> None:
    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        next_day = TARGET + pl.duration(days=1)
        activity = look_up(requests, tables.plan, next_day, pl.col("activity_flag"))
        return requests.with_columns(activity.alias("leaky"))

    leaks = find_leaks(subject, rows, AS_OF_DATES, plan_outputs={"leaky"}, seed=SEED)

    assert {leak.check for leak in leaks} == {PLAN_AFTER_TARGET}


def demand_up_to_as_of(tables: Tables, requests: pl.DataFrame, level: pl.Expr) -> pl.DataFrame:
    """The shape that recovered demand will have: one row per known day, without a horizon."""
    known = tables.history.with_columns(demand=pl.col("sale_amount") - level)
    return known.filter(row_day <= requests["as_of"][0]).select(*SERIES, "dt", "demand")


@pytest.mark.parametrize(
    ("level", "caught_by"),
    [(pl.lit(0.0), set()), (pl.col("sale_amount").mean(), {SCRAMBLED, DELETED})],
)
def test_the_kit_accepts_a_table_per_day(
    rows: pl.DataFrame, level: pl.Expr, caught_by: set[str]
) -> None:
    subject: Subject = lambda tables, requests: demand_up_to_as_of(tables, requests, level)  # noqa: E731

    leaks = find_leaks(subject, rows, AS_OF_DATES, seed=SEED)

    assert {leak.check for leak in leaks} == caught_by


def test_the_kit_refuses_a_date_it_cannot_fully_check(rows: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="is too late"):
        find_leaks(features, rows, [FIRST_DAY + timedelta(days=82)], seed=SEED)


def test_the_kit_refuses_a_change_that_does_nothing(rows: pl.DataFrame) -> None:
    still = rows.with_columns(discount=pl.lit(0.0))

    with pytest.raises(ValueError, match="the change did nothing"):
        find_leaks(features, still, AS_OF_DATES, seed=SEED)
