"""Fake shops where true demand is known, with every forecast scored in three ways.

Among the forecasts is a perfect one, made from the generator's own expected demand. See
docs/decisions/0026.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import KEY, SERIES
from shelfsense_pipeline.forecast.choose import known_days
from shelfsense_pipeline.forecast.metrics import PINBALL, forecast_metrics, weighted
from shelfsense_pipeline.forecast.origin import code_of
from shelfsense_pipeline.forecast.pieces import Pieces
from shelfsense_pipeline.forecast.quantiles import MEAN, POINT, column, points
from shelfsense_pipeline.forecast.run import BASELINES, MAKER, MODELS, Run, Settings
from shelfsense_pipeline.forecast.settings import (
    FORECAST_SETTINGS,
    JUDGING,
    TUNING,
    load_forecast_settings,
)
from shelfsense_pipeline.forecast.truth import read_truth, with_truth
from shelfsense_pipeline.forecast.weights import average_median, day_weights
from shelfsense_pipeline.gates.settings import GATE_SETTINGS, WeightSettings, load_gate_settings
from shelfsense_pipeline.judge.metrics import COVERAGE, WPE, Metrics, measure
from shelfsense_pipeline.recovery.settings import RECOVERY_SETTINGS, load_recovery_settings
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.demand import draw_quantiles
from shelfsense_pipeline.synthetic.generate import Dataset, generate

PERFECT: Final = "perfect"
TRUE_DEMAND: Final = "true demand, all days"
IN_STOCK: Final = "in-stock days"
WEIGHTED: Final = "in-stock days, weighted"
WAYS: Final = (TRUE_DEMAND, IN_STOCK, WEIGHTED)


@dataclass(frozen=True, slots=True)
class ExplainSettings:
    size: str
    seeds: Sequence[int]
    option: str
    draws: int
    draw_seed: int
    ordered: Sequence[str]
    largest_perfect_wpe: float
    harder_follows_busy_days: float
    workers: int
    threads: int


@dataclass(frozen=True, slots=True)
class Score:
    """One forecast, scored in one way. `wpe` is by point forecast: the median, and the mean."""

    loss: float
    coverage: float
    wpe: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class World:
    """One fake dataset, and every score on it, by way of scoring and then by model."""

    seed: int
    follows_busy_days: float
    in_stock: float
    average_weight: float
    scores: Mapping[str, Mapping[str, Score]]

    def order(self, way: str, models: Sequence[str]) -> list[str]:
        """The best model first, by pinball loss."""
        return sorted(models, key=lambda model: self.scores[way][model].loss)


def failures(world: World, settings: ExplainSettings) -> list[str]:
    """Why the weights are not good enough in this world. Empty when they are."""
    found = []
    true, seen = (world.order(way, settings.ordered) for way in (TRUE_DEMAND, WEIGHTED))
    if true != seen:
        found.append(f"the order is {' < '.join(seen)}, and by true demand {' < '.join(true)}")
    bias = world.scores[WEIGHTED][PERFECT].wpe[MEAN]
    if abs(bias) > settings.largest_perfect_wpe:
        found.append(f"the WPE of the perfect forecast is {bias:+.1%}")
    return found


def perfect_forecast(
    data: Dataset,
    truth: pl.DataFrame,
    run: Run,
    config: SyntheticConfig,
    settings: ExplainSettings,
) -> pl.DataFrame:
    """For every scored day, the quantiles of someone who knows how the data is made."""
    expected = data.true_demand.select(
        *(pl.col(name).cast(pl.Int32) for name in SERIES),
        pl.col("dt").str.to_date(),
        pl.Series("expected", data.expected.ravel()),
    )
    asked = truth.join(expected, on=KEY, how="left", validate="1:1", maintain_order="left")
    levels = run.settings.forecast.quantiles
    rng = np.random.default_rng([settings.draw_seed, config.seed])
    quantiles = draw_quantiles(
        asked["expected"].to_numpy(), levels, settings.draws, config.demand, config.quantity, rng
    )
    as_of = pl.lit(run.first_day) + pl.duration(days=pl.col("cutoff") - 1)
    return asked.select(
        *SERIES,
        as_of=as_of,
        horizon=(pl.col("dt") - as_of).dt.total_days(),
        **{column(level): pl.Series(quantiles[:, n]) for n, level in enumerate(levels)},
    )


def score_ways(
    frames: Mapping[str, pl.DataFrame],
    demand: pl.Series,
    weights: WeightSettings,
    settings: Settings,
) -> tuple[float, dict[str, dict[str, Score]]]:
    """The average weight, and the scores. The frames hold the same days, with their sales."""
    forecast = settings.forecast
    plain, ways = (
        forecast_metrics(forecast.quantiles, forecast.interval),
        points(forecast.quantiles),
    )
    weight = day_weights(frames[MODELS[0]], average_median(frames, weights.scale_of), weights)

    def score(days: pl.DataFrame, metrics: Metrics) -> Score:
        def value(metric: str, point: pl.Expr) -> float:
            found = measure(days.with_columns(point.alias(POINT)), metric, metrics)
            if found is None:
                raise ValueError(f"there is no day to work out {metric}")
            return found

        any_point = ways[MEAN]
        return Score(
            loss=value(PINBALL, any_point),
            coverage=value(COVERAGE, any_point),
            wpe={name: value(WPE, point) for name, point in ways.items()},
        )

    found: dict[str, dict[str, Score]] = {way: {} for way in WAYS}
    for model, days in frames.items():
        everything = days.with_columns(truth=demand, never_flagged=pl.lit(True))
        found[TRUE_DEMAND][model] = score(everything, plain)
        found[IN_STOCK][model] = score(known_days(days), plain)
        found[WEIGHTED][model] = score(days.with_columns(weight), weighted(plain))
    return float(weight.to_numpy().mean()), found


def make_world(
    seed: int, follows: float, settings: ExplainSettings, work: Path, config: SyntheticConfig
) -> World:
    """All cutoffs, so 49 days. The data is fake, so no day here is a judging day."""
    config = replace(config, seed=seed, stock=replace(config.stock, follows_busy_days=follows))
    data = generate(config, np.random.default_rng(seed))
    forecast = load_forecast_settings(FORECAST_SETTINGS)
    recovery = load_recovery_settings(RECOVERY_SETTINGS)
    expected, threads = recovery.r2.expected, {"num_threads": settings.threads}
    # The threads change the time, and not the result.
    recipe = Settings(
        replace(
            forecast,
            model=replace(forecast.model, parameters={**forecast.model.parameters, **threads}),
        ),
        replace(
            recovery,
            r2=replace(
                recovery.r2,
                expected=replace(expected, parameters={**expected.parameters, **threads}),
            ),
        ),
    )
    cutoffs = [*forecast.cutoffs[TUNING], *forecast.cutoffs[JUDGING]]
    pieces = Pieces.of(work, code_of(MAKER), recipe.recipe, repr(config))
    run = Run(
        data.train.lazy(),
        config.calendar.first_day,
        [settings.option],
        recipe,
        pieces,
        lambda _: None,
    )
    run.make(cutoffs)

    truth = read_truth(run.rows, run.first_day, cutoffs, forecast.days_ahead, recipe.recovery)
    any_point = points(forecast.quantiles)[MEAN]
    frames = {
        model: with_truth(
            run.load(model, None if model in BASELINES else settings.option, cutoffs),
            truth,
            any_point,
        )
        for model in MODELS
    }
    perfect = perfect_forecast(data, truth, run, config, settings)
    frames = {PERFECT: with_truth(perfect, truth, any_point), **frames}
    known = data.true_demand.select(
        *(pl.col(name).cast(pl.Int32) for name in SERIES),
        pl.col("dt").str.to_date(),
        demand=pl.col("demand_amount"),
    )
    demand = truth.join(known, on=KEY, how="left", validate="1:1", maintain_order="left")["demand"]
    weights = load_gate_settings(GATE_SETTINGS).demand_check.weights
    average, scores = score_ways(frames, demand, weights, recipe)
    in_stock = float(truth["never_flagged"].to_numpy().mean())
    return World(seed, follows, in_stock, average, scores)
