"""R2: Gamma-Poisson shrinkage. It blends the sales seen with the demand expected of the day.

The steps are those of PRD section 4: start from R1, learn expected demand (mu), recover, and repeat
once. Every part has its own file and its own decision, 0015 to 0017.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.profile.tiers import TIERS
from shelfsense_pipeline.recovery.blend import blend
from shelfsense_pipeline.recovery.draws import DemandRange, draw
from shelfsense_pipeline.recovery.expected import DemandSoFar, Expected, expect
from shelfsense_pipeline.recovery.history import Floats, Ints
from shelfsense_pipeline.recovery.method import Estimate, Evidence, respect_sales
from shelfsense_pipeline.recovery.scaling import OBSERVED, scale_up
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.recovery.spread import Spread, fit_spread
from shelfsense_pipeline.recovery.trust import (
    Trust,
    day_moments,
    demand_tiers,
    estimate_trust,
    teaching_days,
)

MODEL: Final = "model"
AVERAGE: Final = "average"


@dataclass(frozen=True, slots=True)
class Belief:
    """Expected demand by day, and the days without a stockout that show how good it is."""

    expected: Expected
    teaching: Ints
    noise: Floats
    shared: Floats

    def trust(self, tier: Ints, settings: RecoverySettings) -> Trust:
        return estimate_trust(
            self.noise, self.shared, tier[self.teaching], len(TIERS), settings.r2.trust
        )


def believe(evidence: Evidence, expected: Expected, settings: RecoverySettings) -> Belief:
    history = evidence.history
    teaching = teaching_days(history, expected.mean, expected.from_model)
    noise, shared = day_moments(
        history.sales[teaching],
        evidence.shares[evidence.group[teaching]],
        expected.mean[teaching],
        settings.r2.trust.split_hours,
    )
    return Belief(expected, teaching, noise, shared)


def recover_mean(evidence: Evidence, expected: Floats, trust: Floats, instead: Floats) -> Floats:
    """The formula, and `instead` where nothing was expected: at the very start of the data."""
    mean = blend(
        evidence.observed_sales, evidence.observed_share, expected, trust, evidence.actual_sales
    )
    return respect_sales(np.where(np.isfinite(expected), mean, instead), evidence)


def learn_belief(evidence: Evidence, settings: RecoverySettings) -> Belief:
    """Two passes. The first learns from R1, and the second from what R2 made of the first."""
    share = evidence.observed_share
    usable = share >= settings.smallest_share_to_scale
    scaled = respect_sales(scale_up(evidence, settings).mean, evidence)

    def learn(demand: Floats, weight: Floats) -> Belief:
        seen = DemandSoFar(demand, weight, usable)
        found = expect(
            evidence.history, seen, settings.r2.expected, settings.features, settings.minimum_rows
        )
        return believe(evidence, found, settings)

    first = learn(scaled, share)
    everyone = np.zeros(len(share), dtype=np.int64)
    trust = np.full(len(share), first.trust(everyone, settings).overall)
    return learn(recover_mean(evidence, first.expected.mean, trust, scaled), np.ones(len(share)))


@dataclass(frozen=True, slots=True)
class Fitted:
    """All that R2 learned. `trust_of_day` is the k that each day uses."""

    belief: Belief
    trust: Trust
    trust_of_day: Floats
    spread: Spread


def fit(
    evidence: Evidence, belief: Belief, settings: RecoverySettings, *, trust_by_tier: bool
) -> Fitted:
    tier = demand_tiers(evidence.history, settings)
    trust = belief.trust(tier, settings)
    of_day = trust.by_group[tier] if trust_by_tier else np.full(len(tier), trust.overall)
    sales = evidence.actual_sales[belief.teaching]
    spread = fit_spread(sales, belief.expected.mean[belief.teaching], settings.r2.spread)
    return Fitted(belief, trust, of_day, spread)


def estimate(evidence: Evidence, fitted: Fitted, settings: RecoverySettings) -> Estimate:
    """The mean, the interval and the draws of every day."""
    fallback = scale_up(evidence, settings)
    expected, from_model = fitted.belief.expected.mean, fitted.belief.expected.from_model
    known = np.isfinite(expected)
    mean = recover_mean(evidence, expected, fitted.trust_of_day, fallback.mean)

    # Where nothing was expected, R1's value stands in, and it gives no range.
    level = np.where(known, expected, 1)
    days = DemandRange(
        evidence.observed_sales,
        np.where(known, evidence.observed_share, 1),
        level,
        fitted.trust_of_day,
        fitted.spread.noise(level, fitted.trust_of_day),
    )

    def with_fallback(values: Floats) -> Floats:
        place, other = (known[:, None], mean[:, None]) if values.ndim == 2 else (known, mean)
        return np.where(place, values, other)

    tail = (1 - settings.r2.interval) / 2
    basis = pl.select(
        pl.when(pl.Series(evidence.observed_share == 1))
        .then(pl.lit(OBSERVED))
        .when(pl.Series(from_model))
        .then(pl.lit(MODEL))
        .when(pl.Series(known))
        .then(pl.lit(AVERAGE))
        .otherwise(fallback.basis)
    ).to_series()
    return Estimate(
        mean,
        basis,
        lower=with_fallback(days.at(tail)),
        upper=with_fallback(days.at(1 - tail)),
        draws=with_fallback(draw(days, evidence.history, settings.seeds)),
    )


def shrink(evidence: Evidence, settings: RecoverySettings) -> Estimate:
    """R2 with the settings of the config."""
    belief = learn_belief(evidence, settings)
    fitted = fit(evidence, belief, settings, trust_by_tier=settings.r2.trust_by_tier)
    return estimate(evidence, fitted, settings)
