"""The days of the dataset, and the weather on them."""

from datetime import date, timedelta

import numpy as np

from shelfsense_pipeline.synthetic.config import CalendarConfig
from shelfsense_pipeline.synthetic.types import Ints


def list_days(config: CalendarConfig) -> list[date]:
    """Every training day, then every evaluation day, with no gaps."""
    total = config.train_days + config.eval_days
    return [config.first_day + timedelta(days=offset) for offset in range(total)]


def non_working_days(days: list[date], config: CalendarConfig) -> Ints:
    """1 on weekends and public holidays, else 0. The dataset calls this `holiday_flag`."""
    holidays = set(config.weekday_holidays)
    return np.array([day.isoweekday() >= 6 or day in holidays for day in days], dtype=np.int64)
