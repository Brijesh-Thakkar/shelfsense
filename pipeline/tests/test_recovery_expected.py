"""The expected demand of a day comes from earlier days, and from what is not its sales or stock."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.recovery.expected import (
    OWN_DAY,
    Block,
    DayFeatures,
    DemandSoFar,
    Expected,
    expect,
    make_blocks,
    pick_series,
    train,
)
from shelfsense_pipeline.recovery.history import Floats, History, read_history
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.generate import Dataset

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

SETTINGS = load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml")
MODEL = SETTINGS.r2.expected
# The `tiny` data has 15 series, too few for the leaves of the real settings: the model would be a
# constant, and could not show that it uses something it should not.
SENSITIVE = replace(MODEL, parameters={**MODEL.parameters, "min_data_in_leaf": 5})
# Day 24, so one block with a model.
CUTOFF = date(2024, 4, 20)


def run(history: History, demand: Floats | None = None) -> Expected:
    sales = history.days["sale_amount"].to_numpy() if demand is None else demand
    everywhere = np.ones(len(sales))
    seen = DemandSoFar(sales, everywhere, everywhere > 0)
    return expect(history, seen, SENSITIVE, SETTINGS.features, SETTINGS.minimum_rows)


def test_a_later_cutoff_adds_blocks_and_moves_none() -> None:
    assert make_blocks(21, MODEL) == []
    assert make_blocks(30, MODEL) == [Block(21, 28), Block(28, 30)]
    assert make_blocks(62, MODEL)[:1] == [Block(21, 28)]
    assert make_blocks(62, MODEL)[-1] == Block(56, 62)


def test_the_first_days_use_a_simple_average_of_earlier_days(
    day: DayMaker, table: TableMaker
) -> None:
    sales = {"2024-03-28": 1.0, "2024-03-29": 3.0, "2024-03-30": 8.0}
    rows = table(*(day({9: amount}, dt=when) for when, amount in sales.items()))

    found = run(read_history(rows, date(2024, 3, 30)))

    assert np.isnan(found.mean[0]), "nothing is known before the first day"
    assert found.mean[1:].tolist() == [1, 2]
    assert not found.from_model.any()


def test_the_model_takes_over_on_its_first_day(tiny: Dataset) -> None:
    history = read_history(tiny.train.lazy(), CUTOFF)

    found = run(history)

    takes_over = history.days["dt"].to_numpy() >= np.datetime64("2024-04-18")
    assert np.array_equal(found.from_model, takes_over)
    assert (found.mean[takes_over] >= MODEL.smallest).all()


def test_the_sales_and_stock_of_a_day_do_not_change_its_own_expected_demand(tiny: Dataset) -> None:
    history = read_history(tiny.train.lazy(), CUTOFF)
    last_day = pl.col("dt") == CUTOFF

    def changed(**values: float) -> Expected:
        columns = [
            pl.when(last_day).then(value).otherwise(pl.col(name)).alias(name)
            for name, value in values.items()
        ]
        return run(replace(history, days=history.days.with_columns(columns)))

    before = run(history)
    assert np.array_equal(
        changed(sale_amount=500, stock_hour6_22_cnt=16).mean, before.mean, equal_nan=True
    )
    # Its price and weather are known by then, so they may change it.
    assert not np.array_equal(changed(discount=0.2).mean, before.mean, equal_nan=True)


def test_a_block_learns_nothing_from_its_own_days_or_later(tiny: Dataset) -> None:
    """Within one cutoff too: new demand from day 29 on moves no expected demand up to day 29."""
    history = read_history(tiny.train.lazy(), date(2024, 5, 1))
    sales = history.days["sale_amount"].to_numpy()
    number = (history.days["dt"].to_numpy() - np.datetime64("2024-03-28")).astype(int) + 1

    before, after = run(history, sales), run(history, np.where(number >= 29, 100, sales))

    assert np.array_equal(before.mean[number <= 29], after.mean[number <= 29], equal_nan=True)
    assert not np.array_equal(before.mean[number > 29], after.mean[number > 29])


def test_the_own_facts_of_a_day_hold_no_sales_and_no_stock(tiny: Dataset) -> None:
    history = read_history(tiny.train.lazy(), CUTOFF)
    source = DayFeatures(history, history.days["sale_amount"].to_numpy(), SETTINGS.features)

    assert not {name for name in OWN_DAY if "sale" in name or "stock" in name or "demand" in name}
    rows = source.of(20, np.array([0, 3]))
    assert rows.shape == (2, len(source.names))
    rain = source.names.index("own_day_precpt")
    wanted = history.days.filter(pl.col("dt") == date(2024, 4, 17))["precpt"].to_numpy()
    assert rows[:, rain].tolist() == wanted[[0, 3]].tolist()


def test_the_loss_gives_a_mean_and_not_a_median() -> None:
    """Skewed demand: the mean is 1, and the median 0.69."""
    rng = np.random.default_rng(1)
    demand = rng.exponential(1, 20_000)
    nothing = rng.random((len(demand), 1))

    model = train(nothing, demand, np.ones(len(demand)), ["nothing"], MODEL)

    assert np.asarray(model.predict(nothing)).mean() == pytest.approx(demand.mean(), rel=0.01)


def test_the_model_always_learns_from_the_same_series() -> None:
    small = replace(MODEL, training_series=10)

    chosen = pick_series(100, small)

    assert len(chosen) == len(set(chosen.tolist())) == 10
    assert chosen.tolist() == sorted(chosen.tolist()) == pick_series(100, small).tolist()
    assert pick_series(5, small).tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"first_training_day": 1}, "a day before it"),
        ({"first_model_day": 8}, "needs training days"),
        ({"rounds": 201}, "from 1 to 200"),
        ({"smallest": 0}, "above 0"),
    ],
)
def test_a_bad_setting_is_refused(change: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        replace(MODEL, **change)
