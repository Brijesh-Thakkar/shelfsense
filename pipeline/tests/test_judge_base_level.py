"""The base level of the pretend stock, by hand, and proof that it ignores the series itself."""

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import shelfsense_pipeline.recovery as recovery
from shelfsense_pipeline.judge.base_level import base_levels, one_day
from shelfsense_pipeline.synthetic.generate import Dataset

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

FIRST, LAST = date(2024, 5, 9), date(2024, 5, 15)
BEFORE = 14


def test_the_product_elsewhere_times_the_size_of_the_store() -> None:
    # Store 0 sells products 0, 1 and 2, and stores 1 and 2 sell products 0 and 1.
    store = np.array([0, 0, 0, 1, 1, 2, 2])
    product = np.array([0, 1, 2, 0, 1, 0, 1])
    average = np.array([9.0, 6, 5, 2, 3, 4, 1])

    level = one_day(average, store, product)

    # Product 0 sells 3 on average in stores 1 and 2. Product 1 sells 6 here, against 2 elsewhere,
    # so this store is 3 times as large. Product 2 is sold nowhere else, so it says nothing.
    assert level[0] == pytest.approx(3 * 3)
    assert level[1] == pytest.approx(2 * 3)
    assert np.isnan(level[2])
    # Store 1, product 0: 6.5 elsewhere. Its product 1 sells 3, against 3.5 elsewhere.
    assert level[3] == pytest.approx(6.5 * 3 / 3.5)


def test_a_store_with_one_product_has_no_known_size() -> None:
    level = one_day(np.array([1.0, 2]), np.array([0, 1]), np.array([0, 0]))

    assert np.isnan(level).all()


def test_the_window_is_the_days_before_and_not_the_day_itself(
    day: DayMaker, table: TableMaker
) -> None:
    start = date(2024, 3, 28)
    # Two stores and two products. Sales on day n are n + 1, and the last day is far higher.
    rows = table(
        *(
            day({9: 99.0 if n == 3 else n + 1}, store_id=s, product_id=p, dt=str(start + n * DAY))
            for n in range(4)
            for s in (1, 2)
            for p in (1, 2)
        )
    )
    last = start + 3 * DAY

    levels = base_levels(rows, last, last, days_before=2)

    assert levels["base"].to_list() == pytest.approx([2.5] * 4)
    with pytest.raises(ValueError, match="needs every day from 2024-03-27"):
        base_levels(rows, last, last, days_before=4)


DAY = timedelta(days=1)


def test_a_series_own_sales_never_change_its_level(tiny: Dataset) -> None:
    own = (pl.col("store_id") == tiny.train["store_id"][0]) & (
        pl.col("product_id") == tiny.train["product_id"][0]
    )
    changed = tiny.train.with_columns(
        sale_amount=pl.when(own).then(pl.col("sale_amount") * 7 + 3).otherwise("sale_amount")
    )

    before, after = (
        base_levels(rows.lazy(), FIRST, LAST, BEFORE) for rows in (tiny.train, changed)
    )

    mine = before.filter(own)["base"].to_numpy()
    assert np.isfinite(mine).all()
    assert after.filter(own)["base"].to_numpy() == pytest.approx(mine, rel=1e-9)
    assert not after.equals(before)


def test_no_recovery_module_mentions_the_judge() -> None:
    folder = Path(recovery.__path__[0])
    modules = list(folder.rglob("*.py"))

    assert len(modules) > 5
    for module in modules:
        text = module.read_text(encoding="utf-8")
        assert "pipeline.judge" not in text, module
        assert "base_level" not in text, module
