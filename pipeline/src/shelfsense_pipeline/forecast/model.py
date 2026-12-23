"""M1 and B2: one LightGBM model per quantile. They differ only in the demand that they are given.

M1 sees recovered demand (R2), and B2 sees raw sales. Rows, features, horizons, series and settings
are the same, so the gap between their scores is what recovery is worth. See docs/decisions/0023.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import lightgbm
import numpy as np
import polars as pl

from shelfsense_pipeline.features.build import RAW_SALES, REQUEST, build_features
from shelfsense_pipeline.features.panel import KEY, SERIES, Panel
from shelfsense_pipeline.features.requests import training_requests
from shelfsense_pipeline.features.settings import FeatureSettings
from shelfsense_pipeline.forecast.data import DEMAND, Known, pick_draws, week_ahead
from shelfsense_pipeline.forecast.quantiles import column, in_order
from shelfsense_pipeline.forecast.settings import ForecastSettings, ModelSettings
from shelfsense_pipeline.recovery.history import Floats
from shelfsense_pipeline.recovery.recover import recover
from shelfsense_pipeline.recovery.settings import RecoverySettings


def recover_demand(known: Known, settings: RecoverySettings) -> pl.DataFrame:
    """R2 once, on the days up to the cutoff."""
    found = recover(known.history, known.cutoff, "r2", settings)
    return found.select(*KEY, "recovered", "draws")


@dataclass(frozen=True, slots=True)
class Lesson:
    """What the models of one cutoff learn from: one row per series and target day (FC-2)."""

    rows: pl.DataFrame
    features: Floats
    target: Floats


def pick_series(series: pl.DataFrame, settings: ModelSettings) -> pl.DataFrame:
    """The series that the models learn from. They depend on the seed only."""
    order = np.random.default_rng(settings.series_seed).permutation(series.height)
    return series[np.sort(order[: settings.training_series])]


def target_table(
    panel: Panel, recovered: pl.DataFrame | None, settings: ModelSettings
) -> pl.Series:
    """The demand to learn, one value per series and day of the panel.

    For M1 it is a random draw of R2, because a mean would make the ranges too narrow. On a day
    without a stockout every draw is the sales of the day.
    """
    if recovered is None:
        return pl.Series(panel.history.values[RAW_SALES].ravel())
    if recovered.height != panel.history.series.height * panel.history.days:
        raise ValueError("recovered demand must hold the same days as the history")
    return pick_draws(recovered.sort(KEY), settings.draw_seed)["target"]


def make_lesson(
    panel: Panel,
    recovered: pl.DataFrame | None,
    settings: ModelSettings,
    features: FeatureSettings,
) -> Lesson:
    """`recovered` is what R2 made of the same days, and None for B2."""
    history = panel.history
    lines = history.series.with_row_index("line")
    rows = training_requests(panel, features).join(
        pick_series(history.series, settings), on=SERIES, how="semi", maintain_order="left"
    )
    line = rows.join(lines, on=SERIES, how="left", maintain_order="left")["line"].to_numpy()
    first = np.datetime64(history.first_day)
    day = (rows["as_of"].to_numpy() - first).astype(np.int64) + rows["horizon"].to_numpy()
    target = target_table(panel, recovered, settings).to_numpy()[line * history.days + day]
    demand = RAW_SALES if recovered is None else DEMAND
    built = build_features(panel, rows, features, demand).drop(REQUEST.names())
    return Lesson(rows, built.to_numpy(), target)


def train(lesson: Lesson, level: float, option: str, settings: ModelSettings) -> lightgbm.Booster:
    parameters = {**settings.parameters, **settings.options[option], "alpha": level}
    table = lightgbm.Dataset(lesson.features, lesson.target)
    return lightgbm.train(parameters, table, num_boost_round=settings.rounds)


def ask_week(
    panel: Panel, demand: str, cutoff: date, days_ahead: int, features: FeatureSettings
) -> tuple[pl.DataFrame, Floats]:
    """The forecasts wanted on the cutoff, for every series, and their features."""
    requests = week_ahead(panel, cutoff, days_ahead)
    built = build_features(panel, requests, features, demand).drop(REQUEST.names())
    return requests, built.to_numpy()


def forecast_options(
    panel: Panel,
    recovered: pl.DataFrame | None,
    options: Sequence[str],
    settings: ForecastSettings,
    features: FeatureSettings,
) -> Iterator[tuple[str, pl.DataFrame]]:
    """The seven quantiles of every series, on the last known day, for each option.

    The features are built once and serve every option.
    """
    history = panel.history
    cutoff = history.first_day + timedelta(days=history.days - 1)
    lesson = make_lesson(panel, recovered, settings.model, features)
    demand = RAW_SALES if recovered is None else DEMAND
    requests, asked = ask_week(panel, demand, cutoff, settings.days_ahead, features)
    for option in options:
        predicted = [
            np.asarray(train(lesson, level, option, settings.model).predict(asked))
            for level in settings.quantiles
        ]
        quantiles = in_order(np.stack(predicted, axis=1))
        yield (
            option,
            requests.with_columns(
                pl.Series(column(level), quantiles[:, place])
                for place, level in enumerate(settings.quantiles)
            ),
        )
