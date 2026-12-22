"""The fitted variance finds the one that made the data."""

from pathlib import Path

import numpy as np
import pytest
from shelfsense_pipeline.recovery.settings import SpreadSettings, load_recovery_settings
from shelfsense_pipeline.recovery.spread import Spread, by_level, fit_spread

SETTINGS = load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml").r2.spread


@pytest.mark.parametrize("true", [Spread(0.5, 1), Spread(0.8, 1.6)])
def test_a_known_variance_is_found_again(true: Spread) -> None:
    rng = np.random.default_rng(5)
    expected = rng.lognormal(0, 0.8, 200_000)
    variance = true.variance(expected)
    sales = rng.gamma(expected**2 / variance, variance / expected)

    found = fit_spread(sales, expected, SETTINGS)

    assert found.scale == pytest.approx(true.scale, rel=0.05)
    assert found.power == pytest.approx(true.power, abs=0.05)


def test_the_noise_and_the_differences_between_days_add_up_to_the_variance() -> None:
    spread, expected, trust = Spread(0.8, 1.4), np.array([0.2, 1, 5]), np.array([0.5, 2, 20])

    noise = spread.noise(expected, trust) * expected

    assert noise + noise / trust == pytest.approx(spread.variance(expected))


def test_few_days_give_a_multiple_of_expected_demand() -> None:
    """The squared errors are 1 and 0, and 5 was expected in total."""
    assert fit_spread(np.array([2.0, 4.0]), np.array([1.0, 4.0]), SETTINGS) == Spread(0.2, 1)
    assert fit_spread(np.array([]), np.array([]), SETTINGS) == Spread(1, 1)


def test_the_table_has_groups_of_equal_size_from_low_to_high() -> None:
    expected = np.arange(1, 101, dtype=np.float64)

    table = by_level(expected + 2, expected, 4)

    assert table["days"].to_list() == [25] * 4
    assert table["expected"].to_list() == [13, 38, 63, 88]
    assert table["variance"].to_list() == [4] * 4


def test_a_bad_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2 groups"):
        SpreadSettings(groups=1, minimum_days=100)
