"""The fit of the random factor to the real run-out hours."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from shelfsense_pipeline.judge.fit import Expected, count_run_outs, fit_factor
from shelfsense_pipeline.judge.run_out import run_out
from shelfsense_pipeline.judge.settings import Factor, load_judge_settings
from shelfsense_pipeline.recovery.history import Floats
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.schema import HOURS_PER_DAY

CONFIG = Path(__file__).parents[2] / "config"
FIT = load_judge_settings(CONFIG / "judge.yaml").fit
DAYS = 60_000


@pytest.fixture(scope="module")
def sales() -> Floats:
    """Days that sell in steps of 0.1 in a third of the hours."""
    rng = np.random.default_rng(5)
    steps = rng.integers(1, 5, (DAYS, HOURS_PER_DAY)) * (rng.random((DAYS, HOURS_PER_DAY)) < 1 / 3)
    return steps / 10


@pytest.fixture(scope="module")
def base(sales: Floats) -> Floats:
    noise = np.random.default_rng(6).lognormal(0, 0.3, DAYS)
    level: Floats = sales.sum(axis=1).mean() * noise
    return level


def test_run_out_days_open_in_stock_and_are_flagged_later() -> None:
    def day(*out: int) -> list[bool]:
        return [hour in out for hour in range(HOURS_PER_DAY)]

    found = count_run_outs(
        np.array([
            # Three run-out days, first flagged at hours 7, 9 and 21. A night flag does not matter.
            day(7, 8), day(2, 9), day(21),
            # In stock from hour 6 to 21, twice, and out at opening, which is not a run-out day.
            day(), day(22, 23), day(6, 7),
        ])
    )  # fmt: skip

    assert found.rate == pytest.approx(3 / 5)
    assert found.by_hour == pytest.approx([1 / 3] * 2 + [2 / 3] * 12 + [1])


@pytest.mark.parametrize("factor", [Factor(0.1, 0.44), Factor(-0.5, 1)])
def test_the_expected_run_outs_are_what_random_draws_give(
    sales: Floats, base: Floats, factor: Factor
) -> None:
    draws = np.random.default_rng(7).lognormal(factor.center, factor.spread, DAYS)
    drawn = count_run_outs(run_out(sales, base * draws).gone)

    expected = Expected(sales, base).run_outs(factor)

    assert expected.gap(drawn) < 0.01
    assert expected.rate == pytest.approx(drawn.rate, abs=0.01)


def test_the_fit_finds_the_factor_that_made_the_run_outs(sales: Floats, base: Floats) -> None:
    true = Factor(0.2, 0.4)
    draws = np.random.default_rng(8).lognormal(true.center, true.spread, DAYS)
    coarse = replace(FIT, step=0.05)

    found = fit_factor(
        Expected(sales, base), count_run_outs(run_out(sales, base * draws).gone), coarse
    )

    assert found.center == pytest.approx(true.center, abs=0.051)
    assert found.spread == pytest.approx(true.spread, abs=0.051)


def test_the_fit_uses_the_tuning_days_only() -> None:
    assert FIT.days == load_recovery_settings(CONFIG / "recovery.yaml").tuning_days
    assert FIT.largest_gap == 0.05
