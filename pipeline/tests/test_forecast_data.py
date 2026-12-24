"""What a cutoff may see, and the draws that M1 learns from."""

from collections.abc import Callable, Sequence
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.forecast.data import (
    ANY_FLAG,
    DEMAND,
    cut,
    forecast_panel,
    known_truth,
    pick_draws,
    series_tier,
    tier_numbers,
    week_ahead,
)
from shelfsense_pipeline.profile.tiers import TierCuts
from shelfsense_pipeline.synthetic.generate import Dataset

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

FIRST_DAY, CUTOFF = date(2024, 3, 28), date(2024, 5, 7)


def recovered_days(days: int, draws: Sequence[Sequence[float]], series: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "store_id": 1,
                "product_id": product,
                "dt": FIRST_DAY + timedelta(days=day),
                "recovered": 1.0,
                "draws": draws[day],
            }
            for product in range(series)
            for day in range(days)
        ]
    )


def test_the_history_ends_on_the_cutoff_and_the_plan_a_week_later(tiny: Dataset) -> None:
    known = cut(tiny.train.lazy(), tiny.train.lazy(), CUTOFF, 7)

    assert known.history.select(pl.max("dt")).collect().item() == "2024-05-07"
    plan = known.plan.collect()
    assert plan["dt"].max() == "2024-05-14"
    assert not {"sale_amount", "hours_sale", "precpt"} & set(plan.columns)


def test_the_panel_holds_recovered_demand_next_to_raw_sales(tiny: Dataset) -> None:
    known = cut(tiny.train.lazy(), tiny.train.lazy(), CUTOFF, 7)
    recovered = tiny.train.select(
        pl.col("store_id", "product_id").cast(pl.Int32),
        pl.col("dt").str.to_date(),
        recovered=pl.col("sale_amount") + 5,
    )

    values = forecast_panel(known, recovered).history.values

    assert np.allclose(values[DEMAND], values["sale_amount"] + 5)
    assert DEMAND not in forecast_panel(known).history.values


def test_a_night_flag_makes_the_truth_unknown(day: DayMaker, table: TableMaker) -> None:
    rows = table(day({10: 1.0}), day({10: 2.0}, out=[3], dt="2024-03-29"))

    panel = forecast_panel(cut(rows, rows, date(2024, 3, 29), 7))

    sales, known = known_truth(panel)
    assert sales.tolist() == [[1.0, 2.0]]
    assert known.tolist() == [[True, False]]
    assert panel.history.values[ANY_FLAG].tolist() == [[0, 1]]


def test_the_tier_never_uses_days_after_the_cutoff(day: DayMaker, table: TableMaker) -> None:
    """The series sells little up to the cutoff, and a lot after it."""
    rows = table(day({10: 1.0}), day({10: 90.0}, dt="2024-03-29"))
    cuts = TierCuts(first_day=1, last_day=62, low_max=2, medium_max=20)

    def tier_on(cutoff: date) -> tuple[str, int]:
        known = cut(rows, rows, cutoff, 7)
        tiers = series_tier(known, FIRST_DAY, cuts, 6)
        return tiers["tier"].item(), int(tier_numbers(forecast_panel(known), tiers)[0])

    assert tier_on(date(2024, 3, 28)) == ("low", 0)
    assert tier_on(date(2024, 3, 29)) == ("high", 2)


def test_every_series_gets_every_horizon(tiny: Dataset) -> None:
    panel = forecast_panel(cut(tiny.train.lazy(), tiny.train.lazy(), CUTOFF, 7))

    asked = week_ahead(panel, CUTOFF, 7)

    assert asked.height == panel.history.series.height * 7
    assert asked["horizon"][:7].to_list() == [1, 2, 3, 4, 5, 6, 7]
    assert asked["as_of"].unique().to_list() == [CUTOFF]


def test_every_row_gets_one_of_its_own_draws() -> None:
    draws = [[day + 0.1, day + 0.2, day + 0.3] for day in range(30)]
    found = pick_draws(recovered_days(30, draws, series=40), seed=1)

    share = found.with_columns(which=((pl.col("target") % 1) * 10).round(0))["which"]
    counts = share.value_counts(sort=True)
    assert sorted(counts["which"].to_list()) == [1, 2, 3]
    # 400 of each are expected.
    assert counts["count"].min() > 330  # type: ignore[operator]
    days = (found["dt"] - FIRST_DAY).dt.total_days()
    assert (found["target"].floor() == days).all()


@pytest.mark.parametrize("days", [5, 20])
def test_a_day_keeps_its_draw_when_later_days_arrive(days: int) -> None:
    draws = [[float(day), day + 0.3, day + 0.6] for day in range(30)]
    everything = pick_draws(recovered_days(30, draws, series=3), seed=1)

    found = pick_draws(recovered_days(days, draws, series=3), seed=1)

    last = FIRST_DAY + timedelta(days=days - 1)
    assert found.equals(everything.filter(pl.col("dt") <= last))
    assert not found.equals(pick_draws(recovered_days(days, draws, series=3), seed=2))
