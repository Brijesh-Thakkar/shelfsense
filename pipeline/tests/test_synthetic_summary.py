"""The printed summary must count correctly."""

import polars as pl
import pytest
from shelfsense_pipeline.synthetic.generate import Dataset
from shelfsense_pipeline.synthetic.summary import example_day, summarise


def test_shares_are_counted_over_the_sixteen_hours() -> None:
    sales = pl.DataFrame(
        {
            # In stock all day, sold out from hour 14, and out all day with one leaked sale.
            "stock_hour6_22_cnt": [0, 8, 16],
            "hours_sale": [[0.1] * 24, [0.1] * 14 + [0.0] * 10, [0.0] * 6 + [0.1] + [0.0] * 17],
            "hours_stock_status": [[0] * 24, [0] * 14 + [1] * 10, [1] * 24],
        }
    )

    assert summarise(sales) == pytest.approx(
        {
            "rows": 3,
            "hours_out_of_stock": 24 / 48,
            "days_with_a_stockout": 2 / 3,
            "days_out_all_day": 1 / 3,
            "partly_out_days_still_out_at_closing": 1,
            "flagged_hours_with_a_sale": 1 / 24,
            "other_hours_with_a_sale": 1,
        }
    )


def test_the_example_day_shows_lost_demand(tiny: Dataset) -> None:
    day = example_day(tiny)

    assert day.select("store_id", "product_id", "dt").unique().height == 1
    assert day["hour"].to_list() == list(range(24))
    assert (day["out_of_stock"][0], day["out_of_stock"][23]) == (0, 1)
    assert day["true_demand"].sum() > day["sale"].sum()
