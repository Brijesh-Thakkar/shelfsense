"""The draws and the range of R2 (REC-4)."""

from datetime import date

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shelfsense_pipeline.recovery.blend import blend, expected_rate
from shelfsense_pipeline.recovery.draws import DemandRange, draw, random_levels
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.synthetic.generate import Dataset

MANY = 200_000


def alike(sales: float, share: float, expected: float, trust: float, noise: float) -> DemandRange:
    """Many days that are all the same."""
    return DemandRange(*(np.full(MANY, value) for value in (sales, share, expected, trust, noise)))


def test_draws_have_the_mean_of_the_formula_and_both_kinds_of_spread() -> None:
    days = alike(sales=1, share=0.4, expected=2, trust=3, noise=0.5)
    numbers = (days.sales, days.share, days.expected, days.trust)

    drawn = days.at(np.random.default_rng(6).random(MANY))

    assert drawn.mean() == pytest.approx(blend(*numbers, days.sales)[0], rel=0.01)
    rate = expected_rate(*numbers)[0]
    chance = 0.5 * rate * 0.6
    unknown_rate = 0.6**2 * 0.5 * rate / (3 + 0.4)
    assert drawn.var() == pytest.approx(chance + unknown_rate, rel=0.02)


def test_the_range_holds_the_share_of_days_that_it_says() -> None:
    """Days made by the model itself, seen until a fixed hour. The 80% range must hold 80%."""
    rng = np.random.default_rng(7)
    share, expected, trust, noise = 0.5, rng.uniform(2, 20, MANY), 2.0, 0.1
    rate = rng.gamma(trust * expected / noise, noise / trust)
    seen, missing = (rng.poisson(rate * part / noise) * noise for part in (share, 1 - share))
    same = (np.full(MANY, value) for value in (share, trust, noise))
    share_of_each, trust_of_each, noise_of_each = same
    days = DemandRange(seen, share_of_each, expected, trust_of_each, noise_of_each)

    demand = seen + missing
    low, high = days.at(0.1), days.at(0.9)

    inside = ((low <= demand) & (demand <= high)).mean()
    print(f"the 80% range holds {inside:.1%}")
    # Demand moves in steps, so the range holds a little more than it says.
    assert 0.8 <= inside < 0.83


@given(
    sales=st.floats(0, 100),
    share=st.floats(0, 1),
    expected=st.floats(0.01, 100),
    trust=st.floats(0.05, 100),
    noise=st.floats(0.05, 5),
    levels=st.tuples(st.floats(0.001, 0.999), st.floats(0.001, 0.999)),
)
def test_no_draw_is_below_the_sales_seen_and_higher_levels_give_more(
    sales: float,
    share: float,
    expected: float,
    trust: float,
    noise: float,
    levels: tuple[float, float],
) -> None:
    day = DemandRange(*(np.array([value]) for value in (sales, share, expected, trust, noise)))
    low, high = (day.at(level)[0] for level in sorted(levels))

    assert sales <= low <= high < np.inf
    if share == 1:
        assert low == high == sales


def test_the_same_seed_gives_the_same_draws(tiny: Dataset) -> None:
    history = read_history(tiny.train.lazy(), date(2024, 4, 10))
    ones = np.ones(len(history.days))
    days = DemandRange(ones, ones * 0.3, ones * 3, ones, ones * 0.1)

    drawn = draw(days, history, [1, 2, 1])

    assert drawn.shape == (len(ones), 3)
    assert np.array_equal(drawn[:, 0], drawn[:, 2])
    assert (drawn[:, 0] != drawn[:, 1]).mean() > 0.5


def test_later_days_do_not_change_the_random_numbers_of_a_day(tiny: Dataset) -> None:
    short, long = (
        random_levels(read_history(tiny.train.lazy(), date(2024, 4, last)), seed=1).reshape(15, -1)
        for last in (10, 20)
    )

    assert np.array_equal(short, long[:, : short.shape[1]])
    assert len(np.unique(long)) == long.size
