"""What a forecast made on a cutoff may see. The raw rows are cut here, before anything else."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.build import RAW_SALES, REQUEST
from shelfsense_pipeline.features.panel import KEY, RAW_PLAN_COLUMNS, SERIES, Panel, make_panel
from shelfsense_pipeline.judge.results import series_tiers
from shelfsense_pipeline.profile.tiers import TIERS, TierCuts
from shelfsense_pipeline.recovery.history import Bools, Floats, Ints
from shelfsense_pipeline.schema import OUT_OF_STOCK

DEMAND: Final = "demand"
ANY_FLAG: Final = "any_flag"
WEATHER: Final = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")
# What the features and the baselines need of the history, next to the key.
NEEDED: Final = (
    *("city_id", "first_category_id", "stock_hour6_22_cnt", RAW_SALES),
    *(*RAW_PLAN_COLUMNS, *WEATHER),
)


@dataclass(frozen=True, slots=True)
class Known:
    """Raw rows up to the cutoff, and the plan of the days after it."""

    history: pl.LazyFrame
    plan: pl.LazyFrame
    cutoff: date


def cut(history: pl.LazyFrame, plan: pl.LazyFrame, cutoff: date, days_ahead: int) -> Known:
    """Both tables may hold later days. Of the plan, only the three planned columns are kept."""
    last_planned = cutoff + timedelta(days=days_ahead)
    return Known(
        history.filter(pl.col("dt") <= cutoff.isoformat()),
        plan.filter(pl.col("dt") <= last_planned.isoformat()).select(*KEY, *RAW_PLAN_COLUMNS),
        cutoff,
    )


def flagged(hours: str = "hours_stock_status") -> pl.Expr:
    """Whether a day has a flag in any of its 24 hours."""
    return pl.col(hours).list.contains(OUT_OF_STOCK)


def forecast_panel(known: Known, recovered: pl.DataFrame | None = None) -> Panel:
    """The days as arrays. With `recovered`, its mean becomes the `demand` column."""
    rows = known.history.select(*KEY, *NEEDED, flagged().cast(pl.Int32).alias(ANY_FLAG))
    if recovered is not None:
        types = known.history.collect_schema()
        demand = recovered.lazy().select(
            *(pl.col(name).cast(types[name]) for name in SERIES),
            pl.col("dt").dt.to_string("%Y-%m-%d"),
            pl.col("recovered").alias(DEMAND),
        )
        rows = rows.join(demand, on=KEY, how="left", validate="1:1")
    return make_panel(rows, known.plan)


def series_tier(known: Known, first_day: date, cuts: TierCuts, decimals: int) -> pl.DataFrame:
    """The demand tier of each series, as it is known on the cutoff.

    The cut points are frozen. The level of a series never uses days after the cutoff, so before
    day 62 it uses fewer days than the tables of recovery do.
    """
    last = min(cuts.last_day, (known.cutoff - first_day).days + 1)
    return series_tiers(known.history, first_day, replace(cuts, last_day=last), decimals)


def tier_numbers(panel: Panel, tiers: pl.DataFrame) -> Ints:
    """0 for low, 1 for medium and 2 for high, one per line of the panel."""
    found = panel.history.series.join(tiers, on=SERIES, how="left", maintain_order="left")
    numbers: Ints = found["tier"].replace_strict(TIERS, range(len(TIERS))).to_numpy()
    return numbers


def week_ahead(panel: Panel, cutoff: date, days_ahead: int) -> pl.DataFrame:
    """One request per series and horizon, series by series."""
    horizons = pl.DataFrame({"horizon": range(1, days_ahead + 1)})
    return (
        panel.history.series.with_columns(as_of=pl.lit(cutoff))
        .join(horizons, how="cross", maintain_order="left_right")
        .select(pl.col(name).cast(dtype) for name, dtype in REQUEST.items())
    )


def known_truth(panel: Panel) -> tuple[Floats, Bools]:
    """Sales of each series and day, and whether they are all that customers wanted."""
    values = panel.history.values
    known: Bools = values[ANY_FLAG] == 0
    return values[RAW_SALES], known


def pick_draws(recovered: pl.DataFrame, seed: int) -> pl.DataFrame:
    """One of the random draws of each day (REC-4), as `target`. A day in stock has only its sales.

    Each date has its own random numbers, so a day keeps its draw when later days arrive.
    """
    dates: Sequence[date] = recovered["dt"].unique().sort().to_list()
    series, draws = recovered.height // len(dates), recovered["draws"].list.len()[0]
    by_day = [
        np.random.default_rng([seed, day.toordinal()]).integers(draws, size=series) for day in dates
    ]
    # The table is sorted by series and then by day.
    chosen = pl.Series("chosen", np.stack(by_day, axis=1).ravel())
    return recovered.with_columns(chosen).select(
        *KEY, target=pl.col("draws").list.get(pl.col("chosen"))
    )
