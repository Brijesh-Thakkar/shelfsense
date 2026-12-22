"""The dates and their weather must look like the real files."""

from datetime import date, timedelta
from itertools import pairwise

from shelfsense_pipeline.synthetic.calendar import list_days
from shelfsense_pipeline.synthetic.config import SyntheticConfig


def test_days_match_the_real_periods_with_no_gaps(tiny_config: SyntheticConfig) -> None:
    days = list_days(tiny_config.calendar)
    train_days = tiny_config.calendar.train_days

    assert (days[0], days[train_days - 1]) == (date(2024, 3, 28), date(2024, 6, 25))
    assert (days[train_days], days[-1]) == (date(2024, 6, 26), date(2024, 7, 2))
    assert len(days) == 97
    assert all(b - a == timedelta(days=1) for a, b in pairwise(days))
