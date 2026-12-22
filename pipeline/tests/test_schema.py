"""The shared description of the dataset must match the PRD, section 3."""

from collections.abc import Callable

import polars as pl
from shelfsense_pipeline.profile.flag_check import flag_means_out_of_stock, hourly_flag_table
from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY, OUT_OF_STOCK, SALES_SCHEMA


def test_one_means_out_of_stock() -> None:
    assert OUT_OF_STOCK == 1


def test_the_flag_check_fails_when_the_flags_are_swapped(
    day: Callable[..., dict[str, object]], table: Callable[..., pl.LazyFrame]
) -> None:
    all_hours = range(HOURS_PER_DAY)
    rows = table(day(dict.fromkeys(all_hours, 1.0)), day(out=all_hours))
    swapped = rows.with_columns(
        hours_stock_status=pl.col("hours_stock_status").list.eval(1 - pl.element())
    )

    assert flag_means_out_of_stock(hourly_flag_table(rows), min_rows=1)
    assert not flag_means_out_of_stock(hourly_flag_table(swapped), min_rows=1)


def test_sixteen_hours_from_six_are_counted() -> None:
    assert list(range(HOURS_PER_DAY))[COUNTED_HOURS] == list(range(6, 22))


def test_columns_have_the_types_of_the_real_files() -> None:
    by_type: dict[pl.DataType, list[str]] = {}
    for name, dtype in SALES_SCHEMA.items():
        by_type.setdefault(dtype, []).append(name)

    assert by_type == {
        pl.Int64(): [
            "city_id",
            "store_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
            "product_id",
        ],
        pl.String(): ["dt"],
        pl.Float64(): [
            "sale_amount",
            "discount",
            "precpt",
            "avg_temperature",
            "avg_humidity",
            "avg_wind_level",
        ],
        pl.List(pl.Float64()): ["hours_sale"],
        pl.Int32(): ["stock_hour6_22_cnt", "holiday_flag", "activity_flag"],
        pl.List(pl.Int64()): ["hours_stock_status"],
    }
