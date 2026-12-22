"""The dates and their weather must look like the real files."""

from datetime import date, timedelta
from itertools import pairwise

import numpy as np
from shelfsense_pipeline.synthetic.calendar import draw_weather, list_days, non_working_days
from shelfsense_pipeline.synthetic.config import SyntheticConfig


def test_days_match_the_real_periods_with_no_gaps(tiny_config: SyntheticConfig) -> None:
    days = list_days(tiny_config.calendar)
    train_days = tiny_config.calendar.train_days

    assert (days[0], days[train_days - 1]) == (date(2024, 3, 28), date(2024, 6, 25))
    assert (days[train_days], days[-1]) == (date(2024, 6, 26), date(2024, 7, 2))
    assert len(days) == 97
    assert all(b - a == timedelta(days=1) for a, b in pairwise(days))


def test_weekends_and_holidays_are_non_working(tiny_config: SyntheticConfig) -> None:
    friday, saturday, sunday, monday = (date(2024, 4, 12) + timedelta(days=n) for n in range(4))
    labour_day = date(2024, 5, 1)

    flags = non_working_days([friday, saturday, sunday, monday, labour_day], tiny_config.calendar)

    assert flags.tolist() == [0, 1, 1, 0, 1]


def test_weather_is_plausible_for_each_city_and_day(tiny_config: SyntheticConfig) -> None:
    weather = draw_weather(3, 97, tiny_config.weather, np.random.default_rng(0))

    assert {values.shape for values in weather.values()} == {(3, 97)}
    assert weather["precpt"].min() == 0 < weather["precpt"].max()
    assert weather["avg_wind_level"].min() >= 0
    assert 0 <= weather["avg_humidity"].min() <= weather["avg_humidity"].max() <= 100
    assert weather["avg_temperature"][:, -14:].mean() > weather["avg_temperature"][:, :14].mean()
