"""Each fact is measured on a tiny table whose answer is worked out by hand."""

from collections.abc import Callable

import polars as pl
import pytest
from shelfsense_pipeline.profile import facts

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

DAYS = ["2024-03-28", "2024-03-29", "2024-03-30"]
ALL_DAY = range(6, 22)
TOLERANCE = 1e-6


def test_missing_values_count_nulls_and_nan(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day(discount=None), day(precpt=float("nan"), city_id=None))

    assert facts.missing_values(rows) == 3


def test_duplicate_rows_count_only_the_repeats(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day(), day(), day(dt=DAYS[1]), day(product_id=2))

    assert facts.duplicate_rows(rows, DAYS) == 2


def test_missing_days_are_added_over_series(day: DayMaker, table: TableMaker) -> None:
    # Product 1 has two of the three days, and product 2 has one.
    rows = table(day(), day(dt=DAYS[2]), day(product_id=2))

    assert facts.missing_days(rows, DAYS) == 3


def test_wrong_daily_totals_ignore_float_rounding(day: DayMaker, table: TableMaker) -> None:
    sales = {8: 0.1, 9: 0.2}
    rows = table(day(sales), day(sales, sale_amount=0.3), day(sales, sale_amount=0.4))

    assert facts.wrong_daily_totals(rows, TOLERANCE) == 1


def test_hours_out_of_stock_ignore_the_night(day: DayMaker, table: TableMaker) -> None:
    # 4 of the 32 hours from 6 to 21. Hours 5 and 22 are outside.
    rows = table(day(out=[5, 6, 7, 20, 21, 22]), day())

    assert facts.hours_out_of_stock(rows) == 4 / 32


def test_days_with_a_stockout_need_one_flagged_hour(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day(out=[23]), day(out=[21]), day(out=ALL_DAY))

    assert facts.days_with_a_stockout(rows) == 2 / 4


def test_days_out_all_day_need_all_sixteen_hours(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day(out=range(7, 24)), day(out=ALL_DAY), day(out=range(24)))

    assert facts.days_out_all_day(rows) == 2 / 4


def test_only_partly_out_days_are_checked_at_closing(day: DayMaker, table: TableMaker) -> None:
    rows = table(
        day(), day(out=ALL_DAY), day(out=[20, 21]), day(out=[10, 21]), day(out=[21]), day(out=[20])
    )

    assert facts.partly_out_days_out_at_closing(rows) == 3 / 4


def test_flagged_hours_with_a_sale(day: DayMaker, table: TableMaker) -> None:
    # Hours 10, 11, 12 and 21 are flagged, and one of them has a sale. Hour 22 is outside.
    rows = table(day({9: 1, 10: 0.1}, out=[10, 11, 12]), day({22: 1}, out=[21, 22]))

    assert facts.flagged_hours_with_a_sale(rows) == 1 / 4


def test_unflagged_hours_with_a_sale(day: DayMaker, table: TableMaker) -> None:
    # Eight hours are not flagged, and two of them have a sale. Hour 5 is outside.
    rows = table(day({5: 1, 6: 1, 7: 0.1, 20: 1}, out=range(14, 22)))

    assert facts.unflagged_hours_with_a_sale(rows) == 2 / 8


def test_products_per_store_count_each_product_once(day: DayMaker, table: TableMaker) -> None:
    # Store 1 has products 1, 2 and 3. Store 2 has product 1 only.
    rows = table(
        day(),
        day(dt=DAYS[1]),
        day(product_id=2),
        day(product_id=3),
        day(store_id=2),
    )

    assert facts.products_per_store_mean(rows) == 2
    assert facts.products_per_store_min(rows) == 1
    assert facts.products_per_store_max(rows) == 3


def test_daily_sales_in_steps_leave_out_zero_days(day: DayMaker, table: TableMaker) -> None:
    # 0.7 and 1.2 are multiples of 0.1, although floats cannot hold them exactly. 0.25 is not.
    rows = table(day(), day({8: 0.7}), day({8: 0.4, 9: 0.8}), day({8: 0.25}))

    assert facts.daily_sales_in_steps(rows, 0.1, TOLERANCE) == pytest.approx(2 / 3)


def test_daily_sales_with_zeros_count_a_zero_day_as_whole(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day({8: 0.7}), day({8: 0.4, 9: 0.8}), day({8: 0.25}))

    assert facts.daily_sales_with_zeros_in_steps(rows, 0.1, TOLERANCE) == 3 / 4


def test_hourly_sales_in_steps_leave_out_zero_hours(day: DayMaker, table: TableMaker) -> None:
    # Two hours of 0.25 add up to a whole step for the day, but neither is one by itself.
    rows = table(day({2: 0.7, 8: 0.25, 9: 0.25}), day({23: 0.3}))

    assert facts.hourly_sales_in_steps(rows, 0.1, TOLERANCE) == 2 / 4
    assert facts.daily_sales_in_steps(rows, 0.1, TOLERANCE) == 1


def test_in_stock_weeks_need_every_day_in_stock(day: DayMaker, table: TableMaker) -> None:
    # The last day is outside the week. Product 2 is out once, and product 3 only at night.
    rows = table(
        *(day(product_id=product, dt=dt) for product in (1, 4) for dt in DAYS[:2]),
        day(dt=DAYS[2], out=[10]),
        day(product_id=2, dt=DAYS[0]),
        day(product_id=2, dt=DAYS[1], out=[10]),
        day(product_id=3, dt=DAYS[0], out=[23]),
        day(product_id=3, dt=DAYS[1]),
    )

    assert facts.in_stock_weeks(rows, DAYS[:2]) == 3 / 4


def test_average_daily_sales_use_only_the_week(day: DayMaker, table: TableMaker) -> None:
    rows = table(day({8: 1}), day({8: 2}, dt=DAYS[1]), day({8: 9}, dt=DAYS[2]))

    assert facts.average_daily_sales(rows, DAYS[:2]) == 1.5


def test_non_working_days(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day(holiday_flag=0), day(holiday_flag=0), day(holiday_flag=0))

    assert facts.non_working_days(rows) == 1 / 4


def test_zero_discounts(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day(discount=0), day(discount=0.01), day(discount=1.2))

    assert facts.zero_discounts(rows) == 1 / 4


def test_discounts_above_one_exclude_full_price(day: DayMaker, table: TableMaker) -> None:
    rows = table(day(), day(discount=0), day(discount=1.01), day(discount=1.2))

    assert facts.discounts_above_one(rows) == 2
