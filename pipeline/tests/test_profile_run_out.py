"""The run-out check, on days whose answer is worked out by hand."""

from collections.abc import Callable

import polars as pl
from shelfsense_pipeline.profile.run_out import RunOut, measure_run_out


def test_only_days_that_open_in_stock_and_run_out_later_count(
    day: Callable[..., dict[str, object]], table: Callable[..., pl.LazyFrame]
) -> None:
    rows = table(
        # Four days count. The hour before has a sale on three, the first flagged hour on one.
        day({9: 1}, out=[10, 11]),
        day({6: 1, 7: 0.1}, out=range(7, 24)),
        day({20: 1}, out=[3, 21]),
        day({8: 1, 15: 1}, out=[10, 15]),
        # These do not: never out, out at opening, and out only after closing.
        day({9: 1}),
        day({9: 1, 10: 1}, out=[6, 10]),
        day({21: 1, 22: 1}, out=[22, 23]),
    )

    assert measure_run_out(rows) == RunOut(
        days=4, first_flagged_hour_with_a_sale=1 / 4, hour_before_with_a_sale=3 / 4
    )
