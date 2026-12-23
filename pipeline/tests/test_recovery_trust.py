"""The estimate of k finds the k that made the data."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.dataset.settings import Range
from shelfsense_pipeline.profile.tiers import series_levels
from shelfsense_pipeline.recovery.history import Floats, read_history
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.recovery.trust import (
    day_moments,
    demand_tiers,
    estimate_trust,
    teaching_days,
)
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml")
TRUST = SETTINGS.r2.trust
SHARES = np.array([0.0] * 6 + [1 / 16] * 16 + [0.0] * 2)
# Sales come in steps of this size, so they are not whole numbers.
STEP = 0.5


def simulate(trust: float, days: int, rng: np.random.Generator) -> tuple[Floats, Floats]:
    """The model behind R2: a random rate for each day, and then independent sales by hour."""
    expected = rng.uniform(0.3, 3, days)
    rate = rng.gamma(trust * expected / STEP, STEP / trust)
    return expected, rng.poisson(rate[:, None] * SHARES / STEP) * STEP


def moments(expected: Floats, sales: Floats) -> tuple[Floats, Floats]:
    shares = np.broadcast_to(SHARES, sales.shape)
    return day_moments(sales, shares, expected, TRUST.split_hours)


@pytest.mark.parametrize("trust", [0.5, 2, 10])
def test_a_known_k_is_found_again(trust: float) -> None:
    found = moments(*simulate(trust, 400_000, np.random.default_rng(3)))

    group = np.zeros(len(found[0]), dtype=np.int64)
    # A large k leaves little to share between the parts, so chance alone moves it by about 3%.
    estimate = estimate_trust(*found, group, 1, TRUST)

    print(f"k is {trust}, and the estimate is {estimate.overall:.3f}")
    assert estimate.overall == pytest.approx(trust, rel=0.1)


def test_each_group_gets_its_own_k_when_it_has_enough_days() -> None:
    rng = np.random.default_rng(4)
    parts = [moments(*simulate(trust, days, rng)) for trust, days in ((1, 100_000), (8, 100_000))]
    few = moments(*simulate(1, 10, rng))
    noise, shared = (np.concatenate(part) for part in zip(*parts, few, strict=True))
    group = np.repeat([0, 1, 2], [100_000, 100_000, 10])

    found = estimate_trust(noise, shared, group, 3, TRUST)

    assert found.by_group[:2] == pytest.approx([1, 8], rel=0.1)
    assert 1 < found.overall < 8
    assert found.by_group[2] == found.overall, "10 days are too few"
    assert found.days.tolist() == [100_000, 100_000, 10]


def test_with_too_few_days_k_is_the_start_value() -> None:
    found = estimate_trust(np.ones(5), np.ones(5), np.zeros(5, dtype=np.int64), 1, TRUST)

    assert found.overall == found.by_group[0] == TRUST.start


def test_k_stays_within_its_limits() -> None:
    """When the parts of a day share nothing, only the expected demand can be trusted."""
    ones, group = np.ones(TRUST.minimum_days), np.zeros(TRUST.minimum_days, dtype=np.int64)

    assert estimate_trust(ones, -ones, group, 1, TRUST).overall == TRUST.limits.max
    assert estimate_trust(ones, ones * 1e-9, group, 1, TRUST).overall == TRUST.limits.max
    assert estimate_trust(-ones, ones, group, 1, TRUST).overall == TRUST.limits.min


def test_only_days_without_any_flag_teach(tiny: Dataset) -> None:
    history = read_history(tiny.train.lazy(), date(2024, 5, 28))
    expected = np.ones(len(history.days))
    expected[0] = np.nan
    late = history.days["dt"].to_numpy() > np.datetime64("2024-04-20")

    from_model = teaching_days(history, expected, late)
    without_model = teaching_days(history, expected, np.zeros_like(late))

    assert late[from_model].all()
    assert 0 < len(from_model) < len(without_model)
    assert 0 not in without_model
    assert not history.flagged[without_model].any()


def test_tiers_use_the_frozen_cuts_and_known_days_only(tiny: Dataset) -> None:
    cutoff = date(2024, 4, 20)
    known = tiny.train.filter(pl.col("dt") <= cutoff.isoformat())
    level = series_levels(known.lazy(), known["dt"].unique().to_list(), 6)["level"].to_numpy()

    found = demand_tiers(read_history(tiny.train.lazy(), cutoff), SETTINGS)

    cuts = SETTINGS.tiers
    wanted = (level > cuts.low_max).astype(int) + (level > cuts.medium_max)
    assert found.reshape(len(level), -1).tolist() == [[one] * 24 for one in wanted]


def test_a_bad_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="hours 1 to 23"):
        replace(TRUST, split_hours=[0])
    with pytest.raises(ValueError, match="hold its start value"):
        replace(TRUST, limits=Range(5, 10))
