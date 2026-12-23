"""The panel puts each value at its own series and day, and refuses incomplete tables."""

from datetime import date

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.features.clean import clean
from shelfsense_pipeline.features.panel import (
    KEY,
    PLAN_COLUMNS,
    SERIES,
    make_grid,
    make_panel,
    panel_of_known_days,
)
from shelfsense_pipeline.synthetic.generate import Dataset

EACH_DAY_ONCE = "every series must have every day exactly once"


def test_every_value_is_at_its_series_and_day(tiny: Dataset) -> None:
    rows = tiny.train.sample(fraction=1, shuffle=True, seed=1)

    panel = make_panel(rows.lazy(), rows.lazy())

    history = panel.history
    assert (history.first_day, history.days) == (date(2024, 3, 28), 90)
    assert history.position(date(2024, 3, 30)) == 2
    ordered = clean(rows.lazy()).sort(KEY).collect()
    for name in ("sale_amount", "discount", "city_id", "discount_was_zero"):
        expected = ordered[name].to_numpy().reshape(-1, 90)
        assert np.array_equal(
            history.values[name],
            expected.astype(history.values[name].dtype),
            equal_nan=name == "discount",
        )
    hourly = np.array(ordered["hours_sale"].to_list(), dtype=np.float32)
    assert np.array_equal(history.values["hours_sale"], hourly.reshape(-1, 90, 24))
    assert history.series.equals(ordered.select(SERIES).unique(maintain_order=True).cast(pl.Int32))


def test_the_plan_keeps_only_planned_columns(tiny: Dataset) -> None:
    panel = make_panel(tiny.train.lazy(), tiny.train.lazy())

    assert set(panel.plan.values) == {*SERIES, *PLAN_COLUMNS}


def test_numbers_take_at_most_32_bits(tiny: Dataset) -> None:
    panel = make_panel(tiny.train.lazy(), tiny.train.lazy())

    assert all(values.itemsize <= 4 for values in panel.history.values.values())


@pytest.mark.parametrize("broken", ["gap", "duplicate", "short"])
def test_an_incomplete_table_is_refused(tiny: Dataset, broken: str) -> None:
    rows = clean(tiny.train.lazy()).collect()
    tables = {
        "gap": pl.concat([rows[:5], rows[6:]]),
        "duplicate": pl.concat([rows[:5], rows[4:5], rows[6:]]),
        "short": rows[:-1],
    }

    with pytest.raises(ValueError, match=EACH_DAY_ONCE):
        make_grid(tables[broken].lazy())


def test_missing_values_and_empty_tables_are_refused(tiny: Dataset) -> None:
    rows = clean(tiny.train.lazy())

    with pytest.raises(ValueError, match="sale_amount has 1350 missing values"):
        make_grid(rows.with_columns(sale_amount=pl.lit(None, pl.Float64)))
    with pytest.raises(ValueError, match="there are no rows"):
        make_grid(rows.head(0))


def test_the_history_and_the_plan_need_the_same_series(tiny: Dataset) -> None:
    one_store = tiny.train.lazy().filter(pl.col("store_id") == pl.col("store_id").min())

    with pytest.raises(ValueError, match="same series"):
        make_panel(tiny.train.lazy(), one_store)


def test_a_panel_of_cleaned_days_equals_the_one_made_from_raw_rows(tiny: Dataset) -> None:
    raw = make_panel(tiny.train.lazy(), tiny.train.lazy())
    cleaned = clean(tiny.train.lazy()).with_columns(pl.col("dt").str.to_date())

    known = panel_of_known_days(cleaned)

    for one, other in ((raw.history, known.history), (raw.plan, known.plan)):
        assert (one.first_day, one.days) == (other.first_day, other.days)
        assert one.values.keys() == other.values.keys()
        for name, values in one.values.items():
            assert np.array_equal(values, other.values[name], equal_nan=name == "discount")
