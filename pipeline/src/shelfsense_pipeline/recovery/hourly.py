"""R3: a model of the sales in one hour fills the hours that a stockout hid. See decision 0019.

It learns from hours in stock only. Like expected demand, it knows the earlier days of a series, and
the price, weather and kind of the day itself. It never sees the day's own sales or stock.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

import lightgbm
import numpy as np
import polars as pl

from shelfsense_pipeline.recovery.expected import DayFeatures, make_blocks
from shelfsense_pipeline.recovery.exposure import measure_exposure
from shelfsense_pipeline.recovery.gamma_poisson import MODEL
from shelfsense_pipeline.recovery.groups import CATEGORY
from shelfsense_pipeline.recovery.history import Bools, Floats, History, Ints
from shelfsense_pipeline.recovery.method import Estimate, Evidence, respect_sales
from shelfsense_pipeline.recovery.scaling import OBSERVED, scale_up
from shelfsense_pipeline.recovery.settings import HourlySettings, RecoverySettings

HOUR: Final = "hour"


@dataclass(frozen=True, slots=True)
class HourKinds:
    """One line per day and one column per hour. An hour that is neither was seen in full."""

    flagged: Bools
    before: Bools

    @classmethod
    def of(cls, history: History, settings: RecoverySettings) -> HourKinds:
        """`before` marks the unflagged hour just before a stockout, as decision 0010 defines it."""
        flagged = history.flagged.copy()
        flagged[:, list(settings.always_observed_hours)] = False
        before = np.zeros_like(flagged)
        before[:, :-1] = ~flagged[:, :-1] & flagged[:, 1:]
        return cls(flagged, before)


@dataclass(frozen=True, slots=True)
class HiddenSales:
    """Expected sales by day: of its flagged hours, and of its hours just before a stockout."""

    flagged: Floats
    before: Floats
    from_model: Bools


def demand_so_far(evidence: Evidence, settings: RecoverySettings) -> Floats:
    """The demand that the features are made of: that of R1, with the exposure of R1.

    So the exposure of R3 changes no feature, and no model has to be trained again for it.
    """
    sales, share = measure_exposure(
        evidence.history, evidence.shares, evidence.group, settings.exposure_of("r1"), settings
    )
    as_r1 = replace(evidence, observed_sales=sales, observed_share=share)
    return respect_sales(scale_up(as_r1, settings).mean, as_r1)


def pick_hours(seen: Bools, day: int, settings: HourlySettings) -> tuple[Ints, Ints]:
    """The series and hours of one day that the model learns from. `day` is a day number.

    Each day has its own generator, so its sample is the same whether or not later days exist.
    """
    places = np.flatnonzero(seen)
    if len(places) > settings.hours_per_day:
        rng = np.random.default_rng([settings.sample_seed, day])
        places = np.sort(rng.choice(places, settings.hours_per_day, replace=False))
    lines, hours = np.unravel_index(places, seen.shape)
    return lines, hours


def train(
    rows: Floats, sales: Floats, names: Sequence[str], settings: HourlySettings
) -> lightgbm.Booster:
    """The Tweedie loss is smallest at the mean, and it fits sales that are often exactly 0."""
    table = lightgbm.Dataset(rows, sales, feature_name=list(names), categorical_feature=[CATEGORY])
    parameters = {**settings.parameters, "tweedie_variance_power": settings.tweedie_power}
    return lightgbm.train(parameters, table, num_boost_round=settings.rounds)


class HourRows:
    """The rows of the model: the features of a day, its category, and the hour."""

    def __init__(self, history: History, source: DayFeatures) -> None:
        self.source = source
        self.names = [*source.names, CATEGORY, HOUR]
        self.category = history.days[CATEGORY].to_numpy()

    def of(self, day: int, features: Floats, lines: Ints, hours: Ints) -> Floats:
        """`features` holds one line per series. The result has one per pair of series and hour."""
        rows = np.empty((len(lines), len(self.names)), dtype=np.float32)
        rows[:, :-2] = features[lines]
        rows[:, -2] = self.category[self.source.places(day, lines)]
        rows[:, -1] = hours
        return rows


def expect_hidden_sales(evidence: Evidence, settings: RecoverySettings) -> HiddenSales:
    """One model per block of days, trained on the days before the block."""
    history, r3 = evidence.history, settings.r3
    kinds = HourKinds.of(history, settings)
    source = DayFeatures(history, demand_so_far(evidence, settings), settings.features)
    maker = HourRows(history, source)
    grid = source.panel.history
    everyone = np.arange(grid.series.height)
    flagged, before = np.zeros(len(history.flagged)), np.zeros(len(history.flagged))
    from_model = np.zeros(len(history.flagged), dtype=np.bool_)
    blocks = make_blocks(grid.days, settings.r2.expected)
    if not blocks:
        return HiddenSales(flagged, before, from_model)

    first, last_start = settings.r2.expected.first_training_day - 1, blocks[-1].start
    # One table for all blocks. It is filled day by day, because joining parts would double it.
    most = (last_start - first) * min(r3.hours_per_day, len(everyone) * kinds.flagged.shape[1])
    rows = np.empty((most, len(maker.names)), dtype=np.float32)
    sales = np.empty(most, dtype=np.float32)
    filled = 0

    def teach(day: int, features: Floats) -> int:
        places = source.places(day, everyone)
        seen = ~kinds.flagged[places] & ~kinds.before[places]
        lines, hours = pick_hours(seen, day, r3)
        end = filled + len(lines)
        rows[filled:end] = maker.of(day, features, lines, hours)
        sales[filled:end] = history.sales[places[lines], hours]
        return end

    for day in range(first, blocks[0].start):
        filled = teach(day, source.of(day, everyone))
    for block in blocks:
        model = train(rows[:filled], sales[:filled], maker.names, r3)
        for day in range(block.start, block.end):
            places, features = source.places(day, everyone), source.of(day, everyone)
            out = kinds.flagged[places]
            lines, hours = np.nonzero(out | kinds.before[places])
            if len(lines):
                found = np.asarray(model.predict(maker.of(day, features, lines, hours)))
                for total, part in ((flagged, out[lines, hours]), (before, ~out[lines, hours])):
                    total[places] = np.bincount(lines, found * part, minlength=len(everyone))
            from_model[places] = True
            # Only the models of later blocks learn from this day.
            if day < last_start:
                filled = teach(day, features)
    return HiddenSales(flagged, before, from_model)


def fill(
    evidence: Evidence, hidden: HiddenSales, exposure: float, settings: RecoverySettings
) -> Estimate:
    """The sales seen, plus what the model expects of the rest. Days before the first model use R1.

    R3 gives no interval and no draws.
    """
    fallback = scale_up(evidence, settings)
    filled = evidence.observed_sales + hidden.flagged + (1 - exposure) * hidden.before
    basis = pl.select(
        pl.when(pl.Series(evidence.observed_share == 1))
        .then(pl.lit(OBSERVED))
        .when(pl.Series(hidden.from_model))
        .then(pl.lit(MODEL))
        .otherwise(fallback.basis)
    ).to_series()
    return Estimate(np.where(hidden.from_model, filled, fallback.mean), basis)


def fill_hours(evidence: Evidence, settings: RecoverySettings) -> Estimate:
    """R3 with the settings of the config."""
    hidden = expect_hidden_sales(evidence, settings)
    return fill(evidence, hidden, settings.exposure_of("r3"), settings)
