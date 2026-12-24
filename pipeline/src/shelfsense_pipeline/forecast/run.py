"""Make every forecast of every cutoff, each from nothing later than its cutoff."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Final

import polars as pl

from shelfsense_pipeline.forecast.baselines import forecast_with_errors, same_weekday_last_week
from shelfsense_pipeline.forecast.data import (
    Known,
    cut,
    forecast_panel,
    series_tier,
    tier_numbers,
)
from shelfsense_pipeline.forecast.model import forecast_options, recover_demand
from shelfsense_pipeline.forecast.pieces import Pieces
from shelfsense_pipeline.forecast.settings import ForecastSettings
from shelfsense_pipeline.forecast.similar_days import similar_scenario_average
from shelfsense_pipeline.recovery.settings import RecoverySettings

B0: Final = "b0"
B1: Final = "b1"
B2: Final = "b2"
M1: Final = "m1"
BASELINES: Final = (B0, B1)
LEARNED: Final = (B2, M1)
# The code that makes forecasts: this module, and all that it imports.
MAKER: Final = "shelfsense_pipeline.forecast.run"
# The order of the tables.
MODELS: Final = (*BASELINES, *LEARNED)


@dataclass(frozen=True, slots=True)
class Settings:
    forecast: ForecastSettings
    recovery: RecoverySettings

    @property
    def recipe(self) -> tuple[object, ...]:
        """All that decides a forecast before calibration. What only scores it is not here."""
        made = self.forecast
        return (
            *(made.quantiles, made.days_ahead, made.model),
            *(made.baseline_errors, made.similar_days, self.recovery),
        )


def forecast_baselines(
    known: Known, first_day: date, settings: Settings
) -> Iterator[tuple[str, pl.DataFrame]]:
    recovery, forecast = settings.recovery, settings.forecast
    panel = forecast_panel(known)
    tiers = series_tier(known, first_day, recovery.tiers, recovery.tier_level_decimals)
    numbers = tier_numbers(panel, tiers)
    rules = {
        B0: same_weekday_last_week,
        B1: lambda view: similar_scenario_average(view, forecast.similar_days),
    }
    for name, rule in rules.items():
        yield name, forecast_with_errors(panel, rule, numbers, forecast)


def forecast_learned(
    known: Known,
    model: str,
    recovered: pl.DataFrame | None,
    options: Sequence[str],
    settings: Settings,
) -> Iterator[tuple[str, pl.DataFrame]]:
    """B2 or M1 with each option. B2 must not get recovered demand."""
    if (model == M1) != (recovered is not None):
        raise ValueError("M1 needs recovered demand, and B2 must not have it")
    panel = forecast_panel(known, recovered)
    return forecast_options(
        panel, recovered, options, settings.forecast, settings.recovery.features
    )


def piece_name(model: str, option: str | None, cutoff: int) -> str:
    return f"{model}-{option}-{cutoff}" if option else f"{model}-{cutoff}"


@dataclass(frozen=True, slots=True)
class Run:
    """All forecasts of some cutoffs. Finished ones are kept in `pieces` and not made again."""

    rows: pl.LazyFrame
    first_day: date
    options: Sequence[str]
    settings: Settings
    pieces: Pieces
    say: Callable[[str], None]

    def keep(self, name: str, table: pl.DataFrame) -> None:
        self.pieces.save(name, table)
        self.say(f"  {datetime.now(UTC):%H:%M:%S} UTC  finished {name}")

    def known(self, cutoff: int) -> Known:
        day = self.first_day + timedelta(days=cutoff - 1)
        return cut(self.rows, self.rows, day, self.settings.forecast.days_ahead)

    def make_baselines(self, cutoff: int) -> None:
        if all(self.pieces.has(piece_name(model, None, cutoff)) for model in BASELINES):
            return
        for model, table in forecast_baselines(self.known(cutoff), self.first_day, self.settings):
            self.keep(piece_name(model, None, cutoff), table)

    def recovered(self, cutoff: int) -> pl.DataFrame:
        name = f"recovered-{cutoff}"
        if not self.pieces.has(name):
            self.keep(name, recover_demand(self.known(cutoff), self.settings.recovery))
        return self.pieces.load(name)

    def make_learned(self, model: str, cutoff: int) -> None:
        missing = [
            option
            for option in self.options
            if not self.pieces.has(piece_name(model, option, cutoff))
        ]
        if not missing:
            return
        demand = self.recovered(cutoff) if model == M1 else None
        found = forecast_learned(self.known(cutoff), model, demand, missing, self.settings)
        for option, table in found:
            self.keep(piece_name(model, option, cutoff), table)

    def make(self, cutoffs: Sequence[int]) -> None:
        for cutoff in cutoffs:
            self.make_baselines(cutoff)
            for model in LEARNED:
                self.make_learned(model, cutoff)

    def load(self, model: str, option: str | None, cutoffs: Sequence[int]) -> pl.DataFrame:
        return pl.concat(self.pieces.load(piece_name(model, option, day)) for day in cutoffs)
