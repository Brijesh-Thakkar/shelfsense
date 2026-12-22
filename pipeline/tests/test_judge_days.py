"""Hidden rows are ordinary raw rows: they pass every row rule, and hold none of the truth."""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.dataset.rules import error_rules
from shelfsense_pipeline.dataset.settings import load_settings
from shelfsense_pipeline.judge.days import Days, read_days, show
from shelfsense_pipeline.judge.run_out import run_out
from shelfsense_pipeline.schema import SALES_SCHEMA
from shelfsense_pipeline.synthetic.generate import Dataset

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

VALIDATION = load_settings(Path(__file__).parents[2] / "config" / "data.yaml").validation
FIRST, LAST = date(2024, 5, 9), date(2024, 5, 15)


@pytest.fixture(scope="module")
def days(tiny: Dataset) -> Days:
    return read_days(tiny.train.lazy(), FIRST, LAST)


@pytest.fixture(scope="module")
def stock(days: Days) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Stock for the days that were in stock, from none at all to more than enough."""
    share = np.random.default_rng(3).uniform(0, 1.5, len(days.sales)).round(1)
    return np.where(days.in_stock, days.sales.sum(axis=1) * share, np.inf)


def test_only_the_asked_days_are_read_sorted_by_day_and_series(days: Days, tiny: Dataset) -> None:
    key = days.rows.select("dt", "store_id", "product_id")

    assert key.equals(key.sort("dt", "store_id", "product_id"))
    assert key["dt"].unique().sort().to_list() == [f"2024-05-{day:02}" for day in range(9, 16)]
    assert key.height == 7 * tiny.train.select("store_id", "product_id").n_unique()


def test_in_stock_ignores_the_night_and_never_flagged_does_not(
    day: DayMaker, table: TableMaker
) -> None:
    rows = table(day({8: 1}), day({8: 1}, out=[2], product_id=2), day(out=[21], product_id=3))
    days = read_days(rows, date(2024, 3, 28), date(2024, 3, 28))

    assert days.in_stock.tolist() == [True, True, False]
    assert days.never_flagged.tolist() == [True, False, False]


def test_hidden_rows_pass_every_row_rule(days: Days, stock: np.ndarray) -> None:
    shown = show(days, run_out(days.sales, stock))

    assert shown.schema == SALES_SCHEMA
    rules = error_rules(VALIDATION, VALIDATION.periods["train"].days())
    broken = shown.select(rule.sum().alias(name) for name, rule in rules.items())
    assert broken.row(0) == (0,) * len(rules)


def test_sales_and_flags_change_together(day: DayMaker, table: TableMaker) -> None:
    rows = table(day({8: 1, 10: 2, 15: 3}, out=[1]))
    days = read_days(rows, date(2024, 3, 28), date(2024, 3, 28))

    shown = show(days, run_out(days.sales, np.array([2.5]))).row(0, named=True)

    assert shown["sale_amount"] == 2.5
    assert shown["hours_sale"] == [*[0] * 8, 1, 0, 1.5, *[0] * 13]
    assert shown["hours_stock_status"] == [0, 1, *[0] * 9, *[1] * 13]
    assert shown["stock_hour6_22_cnt"] == 11


def test_a_day_with_nothing_hidden_keeps_its_exact_row(days: Days, stock: np.ndarray) -> None:
    hiding = run_out(days.sales, stock)
    untouched = pl.Series(hiding.sales.sum(axis=1) == days.sales.sum(axis=1)) & pl.Series(
        ~hiding.gone.any(axis=1)
    )

    assert 0 < untouched.sum() < len(untouched)
    assert show(days, hiding).filter(untouched).equals(days.rows.filter(untouched))


def test_other_hidden_sales_give_exactly_the_same_rows(days: Days) -> None:
    """So nothing about the hidden sales can be read from what is shown."""
    stock = np.where(days.in_stock, days.sales.sum(axis=1) / 2, np.inf)
    hiding = run_out(days.sales, stock)
    other = Days(
        days.rows.with_columns(
            sale_amount=pl.when(pl.Series(hiding.gone.any(axis=1)))
            .then(pl.col("sale_amount") + 700)
            .otherwise("sale_amount")
        ),
        days.sales + 100 * hiding.gone,
        days.flagged,
    )

    assert not other.rows.equals(days.rows)
    assert show(other, run_out(other.sales, stock)).equals(show(days, hiding))
