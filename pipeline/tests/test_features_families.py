"""Each family against numbers worked out by hand, and with too little history."""

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.features import families
from shelfsense_pipeline.features.families import Ask, Family
from shelfsense_pipeline.features.panel import PLAN_COLUMNS, Grid, Panel
from shelfsense_pipeline.features.settings import load_feature_settings
from shelfsense_pipeline.features.view import View

SETTINGS = load_feature_settings(Path(__file__).parents[2] / "config" / "features.yaml")
# A Monday.
AS_OF = date(2024, 5, 6)
MISSING = float("nan")

type Found = dict[str, list[float]]


def make_view(plan: dict[str, list[float]] | None = None, **history: object) -> View:
    """A view from columns written by hand, with one line per series and `as_of` last."""
    columns = {name: np.array(values) for name, values in history.items()}
    series, days = next(iter(columns.values())).shape
    columns.setdefault("discount", np.ones((series, days), dtype=np.float32))
    ahead = {name: np.ones((series, 7), dtype=np.float32) for name in PLAN_COLUMNS}
    ahead |= {
        name: np.array([values] * series, np.float32) for name, values in (plan or {}).items()
    }
    names = pl.DataFrame({"store_id": range(series), "product_id": range(series)})
    first_day = AS_OF - timedelta(days=days - 1)
    history_grid = Grid(first_day, days, names, columns)
    plan_grid = Grid(AS_OF + timedelta(days=1), 7, names, ahead)
    return View(Panel(history_grid, plan_grid), AS_OF, 7)


def run(family: Family, view: View, series: list[int], horizon: list[int]) -> Found:
    """Every value of the family, after checking that it made exactly the listed features."""
    ask = Ask(np.array(series), np.array(horizon), demand="demand")
    found = {name: values.tolist() for name, values in family(view, ask, SETTINGS).items()}
    listed = SETTINGS.features[family.__name__]
    assert list(found) == list(listed)
    assert {len(values) for values in found.values()} == {len(series)}
    return found


def missing(found: Found) -> set[str]:
    return {name for name, values in found.items() if np.isnan(values).all()}


def test_recent_levels() -> None:
    # Series 0 sells 1, 2, ... 28, and series 1 sells ten times as much.
    days = np.arange(1.0, 29.0)
    view = make_view(demand=[days, days * 10])

    found = run(families.recent_levels, view, series=[0, 0, 1], horizon=[1, 7, 7])

    assert found["demand_lag_0d"] == [28, 28, 280]
    assert found["demand_lag_6d"] == [22, 22, 220]
    assert found["demand_same_weekday_1w"] == [22, 28, 280]
    assert found["demand_same_weekday_4w"] == [1, 7, 70]
    assert found["demand_same_weekday_mean"] == [11.5, 17.5, 175]
    assert found["demand_mean_3d"] == [27, 27, 270]
    assert found["demand_mean_28d"] == [14.5, 14.5, 145]
    assert found["demand_std_7d"] == [2, 2, 20]


def test_recent_levels_with_seven_days_of_history() -> None:
    found = run(families.recent_levels, make_view(demand=np.ones((1, 7))), [0], [1])

    assert missing(found) == {
        "demand_same_weekday_2w",
        "demand_same_weekday_3w",
        "demand_same_weekday_4w",
        "demand_same_weekday_mean",
        "demand_mean_14d",
        "demand_mean_28d",
        "demand_std_28d",
    }


def test_recent_levels_with_one_day_of_history() -> None:
    found = run(families.recent_levels, make_view(demand=np.ones((1, 1))), [0, 0], [1, 7])

    assert found["demand_lag_0d"] == [1, 1]
    assert np.array_equal(found["demand_same_weekday_1w"], [MISSING, 1], equal_nan=True)
    assert len(missing(found)) == len(found) - 2


def test_trend() -> None:
    # Series 0 doubles in the last week, and series 1 sells nothing at all.
    view = make_view(demand=[[1.0] * 21 + [2.0] * 7, [0.0] * 28])

    found = run(families.trend, view, [0, 1], [1, 1])

    assert found["demand_trend_7d_14d"][0] == pytest.approx(2 / 1.5)
    assert found["demand_trend_7d_28d"][0] == pytest.approx(2 / 1.25)
    assert all(np.isnan(values[1]) for values in found.values())


def test_trend_is_missing_until_the_long_window_is_full() -> None:
    found = run(families.trend, make_view(demand=np.ones((1, 27))), [0], [1])

    assert missing(found) == {"demand_trend_7d_28d"}


def test_stockouts() -> None:
    hours = [[0] * 20 + [16] + [0, 0, 0, 0, 16, 15, 4], [0] * 28]

    found = run(families.stockouts, make_view(stock_hour6_22_cnt=hours), [0, 1], [1, 7])

    assert found == {
        "stockout_hours_last_day": [4, 0],
        "stockout_hours_mean_7d": [5, 0],
        "full_day_stockouts_7d": [1, 0],
        "stockout_hours_mean_28d": [51 / 28, 0],
        "full_day_stockouts_28d": [2, 0],
    }


def test_stockouts_are_missing_until_the_window_is_full() -> None:
    found = run(families.stockouts, make_view(stock_hour6_22_cnt=[[16] * 6]), [0], [1])

    assert found["stockout_hours_last_day"] == [16]
    assert len(missing(found)) == 4


def test_discount_zeros() -> None:
    zeros = [[True] * 23 + [False, False, True, True, True], [False] * 28]

    found = run(families.discount_zeros, make_view(discount_was_zero=zeros), [0, 1], [1, 7])

    assert found == {
        "discount_zero_last_day": [1, 0],
        "discount_zero_days_7d": [5, 0],
        "discount_zero_days_28d": [26, 0],
    }


def test_discount_zeros_are_missing_until_the_window_is_full() -> None:
    found = run(families.discount_zeros, make_view(discount_was_zero=[[True] * 7]), [0], [1])

    assert missing(found) == {"discount_zero_days_28d"}


def test_plan_uses_the_target_day_and_the_recent_valid_discounts() -> None:
    discount = [[0.1, 0.5, MISSING, 0.5, 1.0, 1.0, MISSING, 1.0], [MISSING] * 8]
    view = make_view(
        discount=discount,
        plan={
            "discount": [0.25, 1, 1, 1, 1, 1, 0.75],
            "activity_flag": [1, 0, 0, 0, 0, 0, 0],
            "non_working_day": [0, 0, 0, 0, 0, 0, 1],
        },
    )

    found = run(families.plan, view, [0, 0, 1], [1, 7, 7])

    assert found["plan_discount"] == [0.25, 0.75, 0.75]
    assert found["plan_activity"] == [1, 0, 0]
    assert found["plan_non_working_day"] == [0, 1, 1]
    assert found["plan_discount_change"][:2] == pytest.approx([-0.55, -0.05])
    assert np.isnan(found["plan_discount_change"][2]), "no valid day, so no recent level"


def test_only_the_change_needs_a_full_window() -> None:
    found = run(families.plan, make_view(demand=np.ones((1, 6))), [0], [1])

    assert missing(found) == {"plan_discount_change"}


def test_calendar() -> None:
    found = run(families.calendar, make_view(demand=[[1.0]]), [0, 0, 0], [1, 6, 7])

    assert AS_OF.weekday() == 0
    assert found == {"target_weekday": [1, 6, 0], "days_ahead": [1, 6, 7]}


@pytest.fixture
def climate() -> Callable[[int], dict[str, Any]]:
    """Each kind of weather goes up by 1 a day, from its own starting point."""

    def make(days: int) -> dict[str, Any]:
        names = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")
        return {name: np.arange(days)[None] + 100.0 * place for place, name in enumerate(names)}

    return make


def test_weather(climate: Callable[[int], dict[str, Any]]) -> None:
    found = run(families.weather, make_view(**climate(9)), [0, 0], [1, 7])

    assert found["precpt_last_day"] == [8, 8]
    assert found["precpt_mean_7d"] == [5, 5]
    assert found["avg_wind_level_last_day"] == [308, 308]
    assert found["avg_wind_level_mean_7d"] == [305, 305]


def test_the_weather_average_needs_a_full_window(
    climate: Callable[[int], dict[str, Any]],
) -> None:
    found = run(families.weather, make_view(**climate(6)), [0], [1])

    assert len(missing(found)) == 4
    assert missing(found) == {name for name in found if name.endswith("_mean_7d")}


def test_group_levels_are_medians_over_all_series_of_the_group() -> None:
    # The fourth series sells far more than the others, and is not asked for.
    demand = np.array([1.0, 2.0, 6.0, 500.0])[:, None] * np.ones(28)
    group = {
        "first_category_id": [7, 7, 7, 8],
        "store_id": [1, 2, 2, 2],
        "city_id": [5, 5, 5, 5],
    }
    codes: dict[str, Any] = {
        name: np.tile(np.array(ids)[:, None], 28) for name, ids in group.items()
    }

    found = run(families.group_levels, make_view(demand=demand, **codes), [0, 1], [1, 7])

    for days in (7, 28):
        assert found[f"category_level_{days}d"] == [2, 2]
        assert found[f"store_level_{days}d"] == [1, 6]
        assert found[f"city_level_{days}d"] == [4, 4]


def test_group_levels_are_missing_until_the_window_is_full() -> None:
    codes: dict[str, Any] = dict.fromkeys(SETTINGS.groups.values(), np.ones((2, 27)))

    found = run(families.group_levels, make_view(demand=np.ones((2, 27)), **codes), [0], [1])

    assert missing(found) == {"category_level_28d", "store_level_28d", "city_level_28d"}


def test_the_families_match_the_list() -> None:
    assert list(families.FAMILIES) == list(SETTINGS.features)
