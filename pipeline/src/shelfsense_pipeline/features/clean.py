"""Fix the known oddities of the raw columns. Sales and stock are never changed."""

from typing import Final

import polars as pl

# The highest valid discount: 1 is the full price.
FULL_PRICE: Final = 1.0


def clean(rows: pl.LazyFrame) -> pl.LazyFrame:
    """Works on history rows and on plan rows, so both get the same treatment.

    A discount of 0 becomes missing, with a flag. `holiday_flag` is 1 on weekends too, so it gets
    an honest name. See PRD section 3, traps 7 and 9.
    """
    discount = pl.col("discount")
    return rows.with_columns(
        discount=pl.when(discount != 0).then(discount.clip(upper_bound=FULL_PRICE)),
        discount_was_zero=discount == 0,
    ).rename({"holiday_flag": "non_working_day"})
