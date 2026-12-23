"""The expected demand of each day (mu), from the days before it. See docs/decisions/0015.

A small LightGBM model is trained once per block of days, on days before the block. The first days
have too little history for a model, and get a simple average instead.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Final

import lightgbm
import numpy as np
import polars as pl

from shelfsense_pipeline.features.build import REQUEST, build_features
from shelfsense_pipeline.features.panel import KEY, SERIES, Panel, panel_of_known_days
from shelfsense_pipeline.features.settings import FeatureSettings
from shelfsense_pipeline.recovery.groups import CATEGORY
from shelfsense_pipeline.recovery.history import Bools, Floats, History, Ints
from shelfsense_pipeline.recovery.scaling import category_medians, series_averages
from shelfsense_pipeline.recovery.settings import ExpectedSettings, MinimumRows

DEMAND: Final = "demand"
# What the features need of the history, next to the key and the demand.
NEEDED: Final = (
    *("city_id", CATEGORY, "stock_hour6_22_cnt", "discount", "discount_was_zero"),
    *("activity_flag", "non_working_day"),
    *("precpt", "avg_temperature", "avg_humidity", "avg_wind_level"),
)
# Known about a day once it is over, and never in a forecast. Its price, activity and kind of day
# are in the features already, as the plan. Its sales and its stock must never be listed here.
OWN_DAY: Final = (
    *("discount_was_zero", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"),
)


@dataclass(frozen=True, slots=True)
class Expected:
    """One value per line of the history. NaN where no earlier day says anything."""

    mean: Floats
    from_model: Bools


@dataclass(frozen=True, slots=True)
class DemandSoFar:
    """What one pass learns from: demand by day, how much each day counts, and which are usable."""

    demand: Floats
    weight: Floats
    usable: Bools


@dataclass(frozen=True, slots=True)
class Block:
    """Days counted from 0. The model of a block learns from the days before `start` only."""

    start: int
    end: int


def make_blocks(days: int, settings: ExpectedSettings) -> list[Block]:
    """They start on fixed days, so a later cutoff adds blocks and moves none."""
    starts = range(settings.first_model_day - 1, days, settings.days_per_model)
    return [Block(start, min(start + settings.days_per_model, days)) for start in starts]


def simple_averages(history: History, seen: DemandSoFar, minimum: MinimumRows) -> Floats:
    """The average of the series' earlier days, or else the median of its category's."""
    days = history.days.select(
        *SERIES,
        "dt",
        CATEGORY,
        demand=pl.when(pl.Series(seen.usable)).then(pl.Series(seen.demand)),
    )
    average = series_averages(days, minimum.series_average)
    median = category_medians(days, average.is_null(), minimum.category_median)
    found = pl.select(pl.coalesce(average, median)).to_series()
    return found.cast(pl.Float64).fill_null(np.nan).to_numpy(writable=True)


class DayFeatures:
    """The features of target days: all date-safe ones of the day before, and the day's own facts.

    They are built with horizon 1, so `as_of` is the day before the target day.
    """

    def __init__(self, history: History, demand: Floats, settings: FeatureSettings) -> None:
        days = history.days.select(*KEY, *NEEDED).with_columns(pl.Series(DEMAND, demand))
        self.panel: Panel = panel_of_known_days(days.lazy())
        self.settings = settings
        self.own = days.select(pl.col(OWN_DAY).cast(pl.Float32))
        self.names = [*settings.descriptions, *(f"own_day_{name}" for name in OWN_DAY)]

    def places(self, target: int, lines: Ints) -> Ints:
        """The lines of the history that hold the target day of these series."""
        return lines * self.panel.history.days + target

    def of(self, target: int, lines: Ints) -> Floats:
        """One row per series, for one target day. `lines` are the series, by their place."""
        grid = self.panel.history
        requests = grid.series[lines].with_columns(
            as_of=pl.lit(grid.first_day + timedelta(days=target - 1)), horizon=1
        )
        safe = build_features(self.panel, requests, self.settings, DEMAND).drop(REQUEST)
        return np.hstack([safe.to_numpy(), self.own[self.places(target, lines)].to_numpy()])


def train(
    features: Floats, demand: Floats, weight: Floats, names: Sequence[str], model: ExpectedSettings
) -> lightgbm.Booster:
    """The Poisson loss is smallest at the mean, and it never predicts below 0."""
    table = lightgbm.Dataset(features, demand, weight=weight, feature_name=list(names))
    return lightgbm.train(dict(model.parameters), table, num_boost_round=model.rounds)


def pick_series(count: int, settings: ExpectedSettings) -> Ints:
    """The series that the model learns from: always the same ones, in the order of the history."""
    chosen = np.random.default_rng(settings.series_seed).permutation(count)
    return np.sort(chosen[: settings.training_series])


def expect(
    history: History,
    seen: DemandSoFar,
    settings: ExpectedSettings,
    features: FeatureSettings,
    minimum: MinimumRows,
) -> Expected:
    """Expected demand for every day of the history, each from earlier days."""
    mean = simple_averages(history, seen, minimum)
    from_model = np.zeros(len(mean), dtype=np.bool_)
    source = DayFeatures(history, seen.demand, features)
    everyone = np.arange(source.panel.history.series.height)
    sample = pick_series(len(everyone), settings)

    rows: list[Floats] = []
    lines: list[Ints] = []

    def teach(day: int, found: Floats) -> None:
        rows.append(found)
        lines.append(source.places(day, sample))

    blocks = make_blocks(source.panel.history.days, settings)
    if blocks:
        for day in range(settings.first_training_day - 1, blocks[0].start):
            teach(day, source.of(day, sample))
    for block in blocks:
        taught = np.concatenate(lines)
        model = train(
            np.concatenate(rows), seen.demand[taught], seen.weight[taught], source.names, settings
        )
        for day in range(block.start, block.end):
            predicted, found = source.places(day, everyone), source.of(day, everyone)
            mean[predicted] = np.asarray(model.predict(found))
            from_model[predicted] = True
            # Only the models of later blocks learn from this day.
            teach(day, found[sample])
    return Expected(np.maximum(mean, settings.smallest), from_model)
