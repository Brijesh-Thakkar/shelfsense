"""Each table of the profile, on rows whose answer is worked out by hand."""

from collections.abc import Callable

import polars as pl
import pytest
from shelfsense_pipeline.profile import tables

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

DAYS = ["2024-03-28", "2024-03-29", "2024-03-30"]
ALL_DAY = range(6, 22)
TOLERANCE = 1e-6


def test_hours_outside_six_to_twenty_one(day: DayMaker, table: TableMaker) -> None:
    # Sales: 2 of 8 are outside. Flags: 3 of 4 are outside, among 2 x 8 hours.
    rows = table(day({5: 1, 6: 3, 21: 3, 22: 1}, out=[0, 21, 22, 23]), day())

    assert tables.outside_stock_hours(rows) == {
        "share_of_sales": 2 / 8,
        "share_of_flagged_hours": 3 / 4,
        "flagged_share_of_these_hours": 3 / 16,
    }


def test_the_stockout_rate_of_an_hour() -> None:
    flags = pl.DataFrame({"hour": [6, 7], "out_rows": [1, 0], "in_rows": [3, 4]})

    assert tables.stockouts_by_hour(flags).rows() == [(6, 0.25), (7, 0.0)]


def test_stockout_rates_are_split_by_city(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day(city_id=2), day(city_id=1, out=ALL_DAY), day(city_id=1, out=[10, 23]), day(city_id=1)
    )

    assert tables.stockouts_by(rows, "city_id").rows() == [
        (1, 3, pytest.approx(17 / 48), pytest.approx(2 / 3), pytest.approx(1 / 3)),
        (2, 1, 0.0, 0.0, 0.0),
    ]
