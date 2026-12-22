"""The features: one small function per family, all described in `config/features.yaml`.

Each function receives a `View`, so it cannot see past `as_of`. When history is too short a feature
is missing (NaN), see docs/decisions/0009.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import Array
from shelfsense_pipeline.features.settings import FeatureSettings
from shelfsense_pipeline.features.view import View
from shelfsense_pipeline.profile.hours import STOCK_HOURS

WEATHER: Final = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")


@dataclass(frozen=True, slots=True)
class Ask:
    """The forecasts wanted on one `as_of` date.

    `series` holds line numbers in the view and `horizon` the days ahead, one of each per forecast.
    `demand` names the column with demand: raw sales, or recovered demand from M2 on.
    """

    series: Array
    horizon: Array
    demand: str


type Features = Mapping[str, Array]
type Family = Callable[[View, Ask, FeatureSettings], Features]


def day_back(values: Array, series: Array, back: int | Array) -> Array:
    """The value `back` days before `as_of`, where 0 is `as_of` itself."""
    days = values.shape[1]
    found = values[series, days - 1 - np.minimum(back, days - 1)]
    return np.where(np.less(back, days), found, np.nan)


def window(view: View, name: str, days: int) -> Array:
    """The last `days` days, or all missing when the history is shorter."""
    values = view.history(name)
    if view.days_known < days:
        return np.full((len(values), days), np.nan, dtype=np.float32)
    return values[:, -days:].astype(np.float32)


def mean(values: Array) -> Array:
    return np.asarray(values.mean(axis=1, dtype=np.float64))


def recent_levels(view: View, ask: Ask, settings: FeatureSettings) -> Features:
    demand = view.history(ask.demand)
    lags = {f"demand_lag_{back}d": day_back(demand, ask.series, back) for back in settings.lag_days}
    # A horizon is at most 7, so the same weekday one week earlier is never after `as_of`.
    weekdays = {
        f"demand_same_weekday_{weeks}w": day_back(demand, ask.series, 7 * weeks - ask.horizon)
        for weeks in settings.same_weekday_weeks
    }
    means = {
        f"demand_mean_{days}d": mean(window(view, ask.demand, days))[ask.series]
        for days in settings.mean_windows
    }
    spreads = {
        f"demand_std_{days}d": window(view, ask.demand, days).std(axis=1, dtype=np.float64)[
            ask.series
        ]
        for days in settings.spread_windows
    }
    weekday_mean = mean(np.stack(list(weekdays.values()), axis=1))
    return {**lags, **weekdays, "demand_same_weekday_mean": weekday_mean, **means, **spreads}


def trend(view: View, ask: Ask, settings: FeatureSettings) -> Features:
    """Demand rises over the period (trap 8), and one ratio says how fast at any sales level."""
    found = {}
    for short, long in settings.trend_windows:
        recent, usual = (mean(window(view, ask.demand, days)) for days in (short, long))
        ratio = np.full(len(usual), np.nan)
        np.divide(recent, usual, out=ratio, where=usual > 0)
        found[f"demand_trend_{short}d_{long}d"] = ratio[ask.series]
    return found


def stockouts(view: View, ask: Ask, settings: FeatureSettings) -> Features:
    """`stock_hour6_22_cnt` counts the hours out of stock from 6 to 21."""
    name = "stock_hour6_22_cnt"
    found = {"stockout_hours_last_day": view.history(name)[ask.series, -1]}
    for days in settings.stockout_windows:
        hours = window(view, name, days)
        all_day = np.where(np.isnan(hours), np.nan, hours == len(STOCK_HOURS))
        found[f"stockout_hours_mean_{days}d"] = mean(hours)[ask.series]
        found[f"full_day_stockouts_{days}d"] = all_day.sum(axis=1)[ask.series]
    return found


def discount_zeros(view: View, ask: Ask, settings: FeatureSettings) -> Features:
    """Only the past can show a discount of 0. The plan never does (docs/decisions/0008)."""
    name = "discount_was_zero"
    found = {"discount_zero_last_day": view.history(name)[ask.series, -1]}
    for days in settings.zero_discount_windows:
        found[f"discount_zero_days_{days}d"] = window(view, name, days).sum(axis=1)[ask.series]
    return found


def plan(view: View, ask: Ask, settings: FeatureSettings) -> Features:
    """The only family that uses the plan, and only for the target day."""
    target = (ask.series, ask.horizon - 1)
    discount = view.plan("discount")[target]
    recent = window(view, "discount", settings.discount_level_window)
    valid = ~np.isnan(recent)
    level = np.full(len(recent), np.nan)
    total = np.where(valid, recent, 0).sum(axis=1, dtype=np.float64)
    np.divide(total, valid.sum(axis=1), out=level, where=valid.any(axis=1))
    return {
        "plan_discount": discount,
        "plan_discount_change": discount - level[ask.series],
        "plan_activity": view.plan("activity_flag")[target],
        "plan_non_working_day": view.plan("non_working_day")[target],
    }


def calendar(view: View, ask: Ask, _: FeatureSettings) -> Features:
    return {
        "target_weekday": (view.as_of.weekday() + ask.horizon) % 7,
        "days_ahead": ask.horizon,
    }


def weather(view: View, ask: Ask, settings: FeatureSettings) -> Features:
    """The weather of the target day is not known when we order (trap 2), so it is not used."""
    days = settings.weather_window
    found = {}
    for name in WEATHER:
        found[f"{name}_last_day"] = view.history(name)[ask.series, -1]
        found[f"{name}_mean_{days}d"] = mean(window(view, name, days))[ask.series]
    return found


def group_levels(view: View, ask: Ask, settings: FeatureSettings) -> Features:
    """Medians, because a few products sell about 20 times the usual (docs/decisions/0009)."""
    found = {}
    for days in settings.group_windows:
        level = pl.Series(mean(window(view, ask.demand, days)), nan_to_null=True)
        for group, column in settings.groups.items():
            members = pl.DataFrame({"group": view.history(column)[:, -1], "level": level})
            median = members.select(pl.col("level").median().over("group")).to_series()
            found[f"{group}_level_{days}d"] = median.to_numpy()[ask.series]
    return found


# The names match the families in `config/features.yaml`, in the same order.
FAMILIES: Final[Mapping[str, Family]] = {
    "recent_levels": recent_levels,
    "trend": trend,
    "stockouts": stockouts,
    "discount_zeros": discount_zeros,
    "plan": plan,
    "calendar": calendar,
    "weather": weather,
    "group_levels": group_levels,
}
