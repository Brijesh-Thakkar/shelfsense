"""B0, and the way in which B0 and B1 get quantiles from their single number."""

from collections.abc import Callable
from datetime import timedelta
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.build import RAW_SALES
from shelfsense_pipeline.features.panel import Panel
from shelfsense_pipeline.features.view import View
from shelfsense_pipeline.forecast.data import known_truth, week_ahead
from shelfsense_pipeline.forecast.quantiles import POINT, column, in_order
from shelfsense_pipeline.forecast.settings import ForecastSettings
from shelfsense_pipeline.profile.tiers import TIERS
from shelfsense_pipeline.recovery.history import Floats, Ints

DAYS_IN_WEEK: Final = 7

# One number per series and day ahead, from what a view shows.
type Rule = Callable[[View], Floats]


def same_weekday_last_week(view: View) -> Floats:
    """B0. For 1 to 7 days ahead, that is the last seven known days in order."""
    days: Floats = view.history(RAW_SALES)[:, -DAYS_IN_WEEK:].astype(np.float64)
    return days


def earlier_errors(
    panel: Panel, rule: Rule, tier: Ints, settings: ForecastSettings
) -> list[list[Floats]]:
    """Truth minus forecast, by tier and horizon, for forecasts whose day has passed.

    The panel ends on the cutoff, so no later day can enter. Only days with a known truth count.
    """
    sales, known = known_truth(panel)
    last = panel.history.days
    chosen, ahead = settings.baseline_errors, settings.days_ahead
    found: list[list[list[Floats]]] = [[[] for _ in range(ahead)] for _ in TIERS]
    for made_on in range(max(chosen.first_day, last - chosen.days), last):
        view = View(panel, panel.history.first_day + timedelta(days=made_on - 1), ahead)
        forecast = rule(view)
        # `made_on` counts days from 1, so it is also the position of the next day.
        for horizon in range(min(ahead, last - made_on)):
            day = made_on + horizon
            for number, by_horizon in enumerate(found):
                rows = known[:, day] & (tier == number)
                by_horizon[horizon].append(sales[rows, day] - forecast[rows, horizon])
    empty = np.empty(0)
    return [[np.concatenate([empty, *parts]) for parts in by_horizon] for by_horizon in found]


def error_quantiles(errors: list[list[Floats]], settings: ForecastSettings) -> Floats:
    """The quantiles of the errors, by tier, horizon and level."""
    table = []
    for by_horizon in errors:
        for horizon, own in enumerate(by_horizon):
            pooled = np.concatenate([one[horizon] for one in errors])
            used = own if len(own) >= settings.baseline_errors.minimum else pooled
            if not len(used):
                raise ValueError(f"no earlier error is known {horizon + 1} days ahead")
            table.append(np.quantile(used, settings.quantiles))
    return np.reshape(table, (len(errors), settings.days_ahead, len(settings.quantiles)))


def forecast_with_errors(
    panel: Panel, rule: Rule, tier: Ints, settings: ForecastSettings
) -> pl.DataFrame:
    """The forecast on the last known day, plus the quantiles of the rule's own earlier errors."""
    history = panel.history
    cutoff = history.first_day + timedelta(days=history.days - 1)
    point = rule(View(panel, cutoff, settings.days_ahead))
    errors = error_quantiles(earlier_errors(panel, rule, tier, settings), settings)
    quantiles = in_order(point[:, :, None] + errors[tier])
    return week_ahead(panel, cutoff, settings.days_ahead).with_columns(
        pl.Series(POINT, point.ravel()),
        *(
            pl.Series(column(level), quantiles[:, :, place].ravel())
            for place, level in enumerate(settings.quantiles)
        ),
    )
