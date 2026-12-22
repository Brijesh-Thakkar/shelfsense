"""The days of the dataset, and the weather on them."""

from datetime import date, timedelta

import numpy as np

from shelfsense_pipeline.synthetic.config import CalendarConfig, WeatherConfig
from shelfsense_pipeline.synthetic.types import Floats, Ints


def list_days(config: CalendarConfig) -> list[date]:
    """Every training day, then every evaluation day, with no gaps."""
    total = config.train_days + config.eval_days
    return [config.first_day + timedelta(days=offset) for offset in range(total)]


def non_working_days(days: list[date], config: CalendarConfig) -> Ints:
    """1 on weekends and public holidays, else 0. The dataset calls this `holiday_flag`."""
    holidays = set(config.weekday_holidays)
    return np.array([day.isoweekday() >= 6 or day in holidays for day in days], dtype=np.int64)


def draw_weather(
    cities: int, days: int, config: WeatherConfig, rng: np.random.Generator
) -> dict[str, Floats]:
    """Weather by city and day, keyed by column name. It warms up from spring to summer."""
    shape = (cities, days)
    rain = rng.exponential(config.rain_mean, shape) * (rng.random(shape) < config.rainy_share)
    warming = np.linspace(config.temperature_first_day, config.temperature_last_day, days)
    temperature = rng.normal(warming, config.temperature_spread, shape)
    humidity = rng.normal(config.humidity_mean, config.humidity_spread, shape)
    wind = rng.normal(config.wind_mean, config.wind_spread, shape)
    return {
        "precpt": rain.round(config.decimals),
        "avg_temperature": temperature.round(config.decimals),
        "avg_humidity": humidity.clip(0, config.humidity_max).round(config.decimals),
        "avg_wind_level": wind.clip(0).round(config.decimals),
    }
