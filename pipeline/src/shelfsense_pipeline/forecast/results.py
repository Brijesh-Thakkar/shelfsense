"""Score every forecast of some cutoffs, and make the choices of the tuning days."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from shelfsense_pipeline.features.panel import SERIES, Panel
from shelfsense_pipeline.features.requests import training_requests
from shelfsense_pipeline.features.settings import FeatureSettings
from shelfsense_pipeline.forecast.choose import (
    known_days,
    pick_option,
    pick_point,
    point_values,
    score,
)
from shelfsense_pipeline.forecast.data import forecast_panel
from shelfsense_pipeline.forecast.metrics import PINBALL
from shelfsense_pipeline.forecast.model import pick_series
from shelfsense_pipeline.forecast.quantiles import MEDIAN, POINT, points
from shelfsense_pipeline.forecast.run import BASELINES, LEARNED, Run
from shelfsense_pipeline.forecast.settings import Chosen, ModelSettings
from shelfsense_pipeline.forecast.truth import read_truth, with_truth
from shelfsense_pipeline.judge.choose import Value


@dataclass(frozen=True, slots=True)
class Results:
    """`scored` is by model, with the chosen settings and point forecast, on all forecast days.

    `losses` is by option and model, and `points` by model and point forecast. Both use only days
    with a known truth. `short_history` is by cutoff, see `share_without_long_history`.
    """

    scored: Mapping[str, pl.DataFrame]
    losses: Mapping[str, Mapping[str, float]]
    points: Mapping[str, Mapping[str, Value]]
    chosen: Chosen
    short_history: Mapping[int, tuple[int, float]]


def share_without_long_history(
    panel: Panel, model: ModelSettings, features: FeatureSettings
) -> tuple[int, float]:
    """The number of training rows, and the share made too early for the longest window."""
    rows = training_requests(panel, features).join(
        pick_series(panel.history.series, model), on=SERIES, how="semi"
    )
    known = (pl.col("as_of") - panel.history.first_day).dt.total_days() + 1
    return rows.height, rows.select((known < max(features.mean_windows)).mean()).item()


def score_forecasts(run: Run, cutoffs: Sequence[int], frozen: Chosen | None = None) -> Results:
    """The picks are made here, unless `frozen` holds them already."""
    forecast, recovery = run.settings.forecast, run.settings.recovery
    truth = read_truth(run.rows, run.first_day, cutoffs, forecast.days_ahead, recovery)
    ways = points(forecast.quantiles)

    scored = {
        model: with_truth(run.load(model, None, cutoffs), truth, pl.col(POINT))
        for model in BASELINES
    }
    # With their median, until the point forecast is chosen. The pinball loss does not use it.
    learned = {
        option: {
            model: with_truth(run.load(model, option, cutoffs), truth, ways[MEDIAN])
            for model in LEARNED
        }
        for option in run.options
    }
    losses = {
        option: {model: score(known_days(days), PINBALL, forecast) for model, days in found.items()}
        for option, found in learned.items()
    }
    option = frozen.option if frozen else pick_option(losses)
    values = {
        model: point_values(known_days(days), forecast) for model, days in learned[option].items()
    }
    chosen = frozen or Chosen(
        option, {model: pick_point(found, forecast) for model, found in values.items()}
    )
    for model, days in learned[option].items():
        scored[model] = days.with_columns(ways[chosen.point[model]].alias(POINT))
    return Results(
        scored=scored,
        losses=losses,
        points=values,
        chosen=chosen,
        short_history={
            cutoff: share_without_long_history(
                forecast_panel(run.known(cutoff)), forecast.model, recovery.features
            )
            for cutoff in cutoffs
        },
    )
