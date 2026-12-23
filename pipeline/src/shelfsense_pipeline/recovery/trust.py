"""How strongly to trust the expected demand (k), by empirical Bayes. See docs/decisions/0016."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from shelfsense_pipeline.features.panel import SERIES
from shelfsense_pipeline.profile.tiers import TIERS, series_levels, tier
from shelfsense_pipeline.recovery.history import Bools, Floats, History, Ints
from shelfsense_pipeline.recovery.settings import RecoverySettings, TrustSettings


@dataclass(frozen=True, slots=True)
class Trust:
    """k over all days, and k of each group, with the days behind it."""

    overall: float
    by_group: Floats
    days: Ints


def demand_tiers(history: History, settings: RecoverySettings) -> Ints:
    """The demand tier of each line: 0 for low, 1 for medium, 2 for high.

    The cuts are the frozen ones. The level of a series comes from the known days only.
    """
    days = history.days.select(*SERIES, "sale_amount", "stock_hour6_22_cnt", dt=pl.lit(""))
    levels = series_levels(days.lazy(), [""], settings.tier_level_decimals)
    number = tier(settings.tiers).replace_strict({name: place for place, name in enumerate(TIERS)})
    joined = history.days.select(SERIES).join(
        levels.select(*SERIES, tier=number), on=SERIES, how="left", maintain_order="left"
    )
    return joined["tier"].to_numpy().astype(np.int64)


def day_moments(
    sales: Floats, shares: Floats, expected: Floats, split_hours: Sequence[int]
) -> tuple[Floats, Floats]:
    """What each fully seen day says about k. `sales` and `shares` have one column per hour.

    A day is split at an hour, and both parts are compared with what was expected of them. If the
    whole day is busier than expected, both parts are too, and their product is above 0. Noise
    moves the two parts independently, so its products cancel out.
    """
    total = sales.sum(axis=1, dtype=np.float64)
    noise, shared = np.zeros(len(total)), np.zeros(len(total))
    for hour in split_hours:
        early = sales[:, :hour].sum(axis=1, dtype=np.float64)
        share = shares[:, :hour].sum(axis=1)
        before = early - share * expected
        after = total - early - (1 - share) * expected
        shared += before * after / expected
        noise += ((1 - share) * before**2 - share * before * after) / expected
    return noise, shared


def divide(
    noise: float, shared: float, days: int, instead: float, settings: TrustSettings
) -> float:
    """k is the noise divided by what the parts share. `instead` is for too few days."""
    if days < settings.minimum_days:
        return instead
    limits = settings.limits
    if shared <= 0:
        return limits.max
    return float(np.clip(noise / shared, limits.min, limits.max))


def estimate_trust(
    noise: Floats, shared: Floats, group: Ints, groups: int, settings: TrustSettings
) -> Trust:
    """k for each group. A group with too few days gets the k of all days."""
    overall = divide(float(noise.sum()), float(shared.sum()), len(noise), settings.start, settings)
    days = np.bincount(group, minlength=groups)
    noises, shares = (np.bincount(group, part, minlength=groups) for part in (noise, shared))
    by_group = [
        divide(float(noises[one]), float(shares[one]), int(days[one]), overall, settings)
        for one in range(groups)
    ]
    return Trust(overall, np.array(by_group), days)


def teaching_days(history: History, expected: Floats, from_model: Bools) -> Ints:
    """The lines of days with no flag in all 24 hours, whose expected demand came from a model.

    Before the first model there are only simple averages, and then those days teach instead.
    """
    known = np.isfinite(expected) & ~history.flagged.any(axis=1)
    modelled = known & from_model
    return np.nonzero(modelled if modelled.any() else known)[0]
