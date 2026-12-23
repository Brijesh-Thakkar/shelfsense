"""The two choices of the tuning days: the settings of the models, and the point forecast."""

from collections.abc import Mapping
from statistics import fmean

import polars as pl

from shelfsense_pipeline.forecast.metrics import forecast_metrics
from shelfsense_pipeline.forecast.quantiles import POINT, points
from shelfsense_pipeline.forecast.settings import ForecastSettings
from shelfsense_pipeline.judge.choose import Value, pick
from shelfsense_pipeline.judge.metrics import WAPE, WPE, measure


def known_days(scored: pl.DataFrame) -> pl.DataFrame:
    """The days with no flag in all 24 hours. Every choice and every main table uses only these."""
    return scored.filter("never_flagged")


def score(days: pl.DataFrame, metric: str, settings: ForecastSettings) -> float:
    found = measure(days, metric, forecast_metrics(settings.quantiles, settings.interval))
    if found is None:
        raise ValueError(f"there is no day to work out {metric}")
    return found


def pick_option(losses: Mapping[str, Mapping[str, float]]) -> str:
    """The lowest pinball loss, averaged over the models. `losses` is by option and then by model.

    M1 and B2 must share their settings, so neither may choose alone.
    """
    return min(losses, key=lambda option: fmean(losses[option].values()))


def point_values(days: pl.DataFrame, settings: ForecastSettings) -> dict[str, Value]:
    """The WAPE and WPE of each point forecast."""
    found = {}
    for name, value in points(settings.quantiles).items():
        with_point = days.with_columns(value.alias(POINT))
        found[name] = Value(*(score(with_point, metric, settings) for metric in (WAPE, WPE)))
    return found


def pick_point(values: Mapping[str, Value], settings: ForecastSettings) -> str:
    """The rule of the recovery choices, with a wider tolerance."""
    return pick(values, settings.point_tolerance)
