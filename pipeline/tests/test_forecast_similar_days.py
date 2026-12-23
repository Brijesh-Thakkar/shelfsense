"""B1 against a slow copy of the official formula, and cases that the official code never met."""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.features.view import View
from shelfsense_pipeline.forecast.data import cut, forecast_panel
from shelfsense_pipeline.forecast.settings import load_forecast_settings
from shelfsense_pipeline.forecast.similar_days import (
    FREE,
    day_kinds,
    filled,
    kind_ratios,
    similar_scenario_average,
)
from shelfsense_pipeline.recovery.history import Floats
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_forecast_settings(Path(__file__).parents[2] / "config" / "forecast.yaml")
SIMILAR = SETTINGS.similar_days
FIRST_DAY = date(2024, 3, 28)


def view_on(rows: pl.DataFrame, as_of: date) -> View:
    return View(forecast_panel(cut(rows.lazy(), rows.lazy(), as_of, 7)), as_of, 7)


def official(rows: pl.DataFrame, as_of: date) -> Floats:
    """The official formula without rain, written as plain loops over one series at a time."""
    known = (as_of - FIRST_DAY).days + 1
    dates = [FIRST_DAY + timedelta(days=day) for day in range(known + 7)]
    table = rows.filter(pl.col("dt") <= dates[-1].isoformat()).sort("store_id", "product_id", "dt")
    shape = (-1, known + 7)
    sales, price, holiday = (
        table[name].to_numpy().reshape(shape)
        for name in ("sale_amount", "discount", "holiday_flag")
    )
    kinds = []
    for place, when in enumerate(dates):
        labour = when.isoformat() in {"2024-05-02", "2024-05-03", "2024-05-04"}
        if holiday[0, place] == 1 and not labour:
            kinds.append(5)
        else:
            kinds.append(0 if when.weekday() in (5, 6) else when.weekday())
    mean = np.array(
        [
            [
                np.mean([one[d] for d in range(known) if kinds[d] == kind]) + 0.001
                for kind in range(6)
            ]
            for one in sales
        ]
    )
    ratio = np.array([[np.median(mean[:, a] / mean[:, b]) for b in range(6)] for a in range(6)])

    found = np.zeros((len(sales), 7))
    for line in range(len(sales)):
        for ahead in range(7):
            target = kinds[known + ahead]
            weights, values = [], []
            for day in range(known):
                distance = (known - day) / 5
                if (target == 5) == (kinds[day] == 5):
                    distance -= 3
                if target != 5 and kinds[day] == 5:
                    distance += 3
                if target == kinds[day]:
                    distance -= 3
                distance = min(max(distance, 1), 18)
                same_price = 1 - abs(price[line, known + ahead] - price[line, day])
                weights.append(np.exp((18 - distance) * same_price**2))
                values.append(ratio[target, kinds[day]] * sales[line, day])
            found[line, ahead] = np.dot(weights, values) / np.sum(weights)
    return found


@pytest.mark.parametrize("known", [41, 62, 83])
def test_it_gives_the_numbers_of_the_official_formula(tiny: Dataset, known: int) -> None:
    as_of = FIRST_DAY + timedelta(days=known - 1)
    rows = tiny.train.with_columns(discount=pl.col("discount").clip(0.1, 1))

    found = similar_scenario_average(view_on(rows, as_of), SIMILAR)

    assert np.allclose(found, official(rows, as_of), rtol=1e-4)


def test_the_kinds_of_day_follow_the_official_calendar(tiny: Dataset) -> None:
    kinds = day_kinds(view_on(tiny.train, date(2024, 5, 7)), 7, SIMILAR)[0]
    by_date = {FIRST_DAY + timedelta(days=place): kind for place, kind in enumerate(kinds)}

    assert by_date[date(2024, 3, 28)] == 3
    assert by_date[date(2024, 3, 30)] == FREE
    assert by_date[date(2024, 5, 1)] == FREE
    # Three days of the holiday count as working days, and the Saturday among them as a Monday.
    assert [by_date[date(2024, 5, day)] for day in (2, 3, 4)] == [3, 4, 0]
    assert len(by_date) == 41 + 7


@pytest.mark.parametrize("known", [1, 2, 3, 5])
def test_a_missing_kind_of_day_never_leaves_a_forecast_empty(tiny: Dataset, known: int) -> None:
    """The first days are a Thursday, a Friday and a weekend, so most kinds are missing."""
    as_of = FIRST_DAY + timedelta(days=known - 1)

    found = similar_scenario_average(view_on(tiny.train, as_of), SIMILAR)

    assert found.shape[1] == 7
    assert np.isfinite(found).all()
    assert (found >= 0).all()


def test_a_kind_without_history_is_not_adjusted() -> None:
    sales, kinds = np.array([[2.0, 6.0]]), np.array([[0, 1]])

    ratios = kind_ratios(sales, kinds, 0.0)

    assert ratios[1, 0] == 3
    assert ratios[0, 1] == pytest.approx(1 / 3)
    assert (ratios[FREE] == 1).all()
    assert (ratios[:, FREE] == 1).all()


def test_a_missing_discount_is_the_last_valid_one() -> None:
    none = np.nan
    found = filled(np.array([[none, 0.8, none, none, 0.5], [none] * 5], dtype=np.float32))

    assert found == pytest.approx(np.array([[1, 0.8, 0.8, 0.8, 0.5], [1] * 5]))


def test_weights_follow_the_day_and_the_price(tiny: Dataset) -> None:
    """The same constants must be used as in the config, so a changed one changes the result."""
    view = view_on(tiny.train, date(2024, 5, 7))

    changed = similar_scenario_average(view, replace(SIMILAR, same=0))

    assert not np.allclose(changed, similar_scenario_average(view, SIMILAR))
