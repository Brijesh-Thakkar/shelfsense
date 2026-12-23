"""R3 learns from hours that were seen in full, and fills the others."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.recovery import hourly
from shelfsense_pipeline.recovery.history import Floats, History, read_history
from shelfsense_pipeline.recovery.hourly import (
    HiddenSales,
    HourKinds,
    expect_hidden_sales,
    fill,
    fill_hours,
    pick_hours,
    train,
)
from shelfsense_pipeline.recovery.method import Evidence, to_table
from shelfsense_pipeline.recovery.recover import weigh
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.generate import Dataset

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

BASE = load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml")
# Few rounds and small leaves, so that a small table is learned quickly and any change shows.
PARAMETERS = {**BASE.r3.parameters, "min_data_in_leaf": 5, "learning_rate": 0.3}
SETTINGS = replace(BASE, r3=replace(BASE.r3, rounds=20, parameters=PARAMETERS))
# Day 31, so two blocks with a model.
CUTOFF = date(2024, 4, 27)


@pytest.fixture(scope="module")
def history(tiny: Dataset) -> History:
    return read_history(tiny.train.lazy(), CUTOFF)


def test_only_hours_seen_in_full_are_neither_flagged_nor_before_a_stockout(
    day: DayMaker, table: TableMaker
) -> None:
    rows = table(day({9: 2}, out=[0, 11, 12, 20, 23]))

    kinds = HourKinds.of(read_history(rows, date(2024, 3, 28)), SETTINGS)

    assert np.flatnonzero(kinds.flagged[0]).tolist() == [0, 11, 12, 20, 23]
    assert np.flatnonzero(kinds.before[0]).tolist() == [10, 19, 22]


def test_hours_that_always_count_as_observed_are_no_stockout(
    day: DayMaker, table: TableMaker
) -> None:
    known = read_history(table(day({9: 2}, out=[2, 11])), date(2024, 3, 28))

    kinds = HourKinds.of(known, replace(SETTINGS, always_observed_hours=[2]))

    assert np.flatnonzero(kinds.flagged[0]).tolist() == [11]
    assert np.flatnonzero(kinds.before[0]).tolist() == [10]


def test_the_sample_of_a_day_is_fixed_and_holds_only_seen_hours() -> None:
    seen = np.random.default_rng(1).random((50, 24)) < 0.5
    small = replace(SETTINGS.r3, hours_per_day=100)

    lines, hours = pick_hours(seen, 5, small)

    assert len({*zip(lines.tolist(), hours.tolist(), strict=True)}) == 100
    assert seen[lines, hours].all()
    assert np.array_equal(pick_hours(seen, 5, small)[0], lines)
    assert not np.array_equal(pick_hours(seen, 6, small)[0], lines)
    everything = pick_hours(seen, 5, replace(small, hours_per_day=5000))
    assert len(everything[0]) == seen.sum()


def test_the_model_learns_only_from_hours_seen_in_full(
    history: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sales in flagged hours and in hours before a stockout are changed, and no model notices."""
    learned: list[Floats] = []

    def spy(rows: Floats, sales: Floats, *others: object) -> object:
        learned.append(np.column_stack([rows, sales]))
        return train(rows, sales, *others)  # type: ignore[arg-type]

    monkeypatch.setattr(hourly, "train", spy)
    kinds = HourKinds.of(history, SETTINGS)
    evidence = weigh(history, SETTINGS, 1)
    marked = np.where(kinds.flagged | kinds.before, 999, history.sales).astype(np.float32)
    # The daily totals stay, so the features stay as well.
    monkeypatch.setattr(hourly, "demand_so_far", lambda *_: history.days["sale_amount"].to_numpy())

    before = expect_hidden_sales(evidence, SETTINGS)
    after = expect_hidden_sales(replace(evidence, history=replace(history, sales=marked)), SETTINGS)

    assert (kinds.before & (history.sales > 0)).any()
    assert len(learned) == 4
    assert max(rows[:, -1].max() for rows in learned) < 999
    assert np.array_equal(before.flagged, after.flagged)
    assert np.array_equal(before.before, after.before)


def test_a_day_teaches_only_later_blocks(history: History) -> None:
    """New sales on day 29, the first day of the second block, move no answer up to day 29."""
    number = (history.days["dt"].to_numpy() - np.datetime64("2024-03-28")).astype(int) + 1
    late = number >= 29
    more = history.sales * np.where(late, 7, 1)[:, None].astype(np.float32)
    total = pl.Series(history.days["sale_amount"].to_numpy() * np.where(late, 7, 1))
    changed = History(
        history.days.with_columns(sale_amount=total), more.astype(np.float32), history.flagged
    )
    evidence = weigh(history, SETTINGS, 1)

    before = expect_hidden_sales(evidence, SETTINGS)
    after = expect_hidden_sales(
        replace(evidence, history=changed, observed_sales=total.to_numpy()), SETTINGS
    )

    assert np.array_equal(before.flagged[number <= 29], after.flagged[number <= 29])
    assert not np.array_equal(before.flagged[number > 29], after.flagged[number > 29])


def test_the_hour_before_a_stockout_adds_the_part_that_was_not_seen(
    day: DayMaker, table: TableMaker
) -> None:
    """It sold 3 in hours 9 and 10, and 1 in a flagged hour. The model expects 5 and 2 more."""
    rows = table(day(out=[], dt="2024-03-28"), day({9: 1, 10: 2, 12: 1}, out=range(11, 24)))
    rows = rows.with_columns(dt=pl.Series(["2024-03-28", "2024-03-29"]))
    history = read_history(rows, date(2024, 3, 29))
    minimum = replace(SETTINGS.minimum_rows, pattern=0)
    settings = replace(SETTINGS, minimum_rows=minimum)
    evidence = hourly_evidence(history)
    hidden = HiddenSales(np.array([0.0, 5]), np.array([0.0, 2]), np.array([False, True]))

    found = {
        exposure: to_table(evidence, fill(evidence, hidden, exposure, settings))
        for exposure in (0.5, 0.75, 1)
    }

    assert [table["recovered"][1] for table in found.values()] == [9, 8.5, 8]
    assert found[1]["basis"].to_list() == ["observed", "model"]
    assert found[1].select("lower", "upper", "draws").null_count().row(0) == (2, 2, 2)


def hourly_evidence(history: History) -> Evidence:
    """The second day showed 3 in the hours up to 10."""
    return Evidence(
        history,
        shares=np.full((1, 24), 1 / 24),
        group=np.zeros(2, dtype=np.int64),
        observed_sales=np.array([0.0, 3]),
        observed_share=np.array([1, 11 / 24]),
    )


def test_a_new_exposure_changes_no_model(history: History) -> None:
    one, other = (
        expect_hidden_sales(weigh(history, SETTINGS, exposure), SETTINGS) for exposure in (0.5, 1)
    )

    assert np.array_equal(one.flagged, other.flagged)
    assert np.array_equal(one.before, other.before)
    assert one.before.sum() > 0


def test_the_first_days_use_r1_and_later_days_the_model(history: History) -> None:
    found = to_table(evidence := weigh(history, SETTINGS, 1), fill_hours(evidence, SETTINGS))

    modelled = found.filter(pl.col("dt") >= date(2024, 4, 18), pl.col("observed_share") < 1)
    assert modelled.height > 0
    assert modelled["basis"].unique().to_list() == ["model"]
    early = found.filter(pl.col("dt") < date(2024, 4, 18))
    assert "model" not in early["basis"].to_list()
    assert "scaled" in early["basis"].to_list()


def test_the_loss_gives_a_mean_when_most_hours_sell_nothing() -> None:
    rng = np.random.default_rng(1)
    sales = np.where(rng.random(20_000) < 0.3, rng.exponential(1, 20_000), 0)
    rows = np.column_stack([rng.random(len(sales)), np.zeros(len(sales))])

    model = train(rows, sales, ["nothing", "first_category_id"], BASE.r3)

    assert np.asarray(model.predict(rows)).mean() == pytest.approx(sales.mean(), rel=0.02)
