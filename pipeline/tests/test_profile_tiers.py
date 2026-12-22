"""Demand tiers, on levels worked out by hand."""

from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.profile.settings import load_profile_settings
from shelfsense_pipeline.profile.tiers import (
    TierCuts,
    find_cuts,
    load_cuts,
    save_cuts,
    series_levels,
    tier,
)

type DayMaker = Callable[..., dict[str, object]]
type TableMaker = Callable[..., pl.LazyFrame]

CONFIG = Path(__file__).parents[2] / "config" / "profile.yaml"
DAYS = ["2024-03-28", "2024-03-29"]
LATER = "2024-03-30"


def test_levels_use_in_stock_days_and_fall_back_to_all_days(
    day: DayMaker, table: TableMaker
) -> None:
    rows = table(
        # Product 1 was out on its second day. A flag at night does not count.
        day({8: 2}, out=[23]),
        day({8: 9}, out=[10], dt=DAYS[1]),
        # Product 2 was out on both days.
        day({8: 1}, out=[10], product_id=2),
        day({8: 2}, out=[10], product_id=2, dt=DAYS[1]),
    )

    levels = series_levels(rows, DAYS, decimals=6)

    assert levels.select("product_id", "level", "used_all_days").rows() == [
        (1, 2.0, False),
        (2, 1.5, True),
    ]


def test_later_days_cannot_change_a_level(day: DayMaker, table: TableMaker) -> None:
    early = day({8: 1}, out=[10])
    alone = series_levels(table(early), DAYS, decimals=6)
    with_future = series_levels(table(early, day({8: 99}, dt=LATER)), DAYS, decimals=6)

    assert with_future.equals(alone)


def test_the_tier_days_end_before_every_validation_fold() -> None:
    settings = load_profile_settings(CONFIG)

    assert (settings.tier_days.first, settings.tier_days.last) == (1, 62)
    assert settings.tier_days.last < min(fold.first for fold in settings.validation_folds)


def test_each_tier_gets_a_third_of_the_series() -> None:
    levels = pl.DataFrame({"level": [0.6, 0.1, 0.5, 0.2, 0.4, 0.3]})

    cuts = find_cuts(levels, 1, 62)

    assert (cuts.low_max, cuts.medium_max) == (0.2, 0.4)
    assert levels.select(tier(cuts)).to_series().to_list() == [
        "high", "low", "high", "low", "medium", "medium",
    ]  # fmt: skip


def test_the_cuts_are_written_once(tmp_path: Path) -> None:
    path, cuts = tmp_path / "tiers.yaml", TierCuts(1, 62, 0.25, 0.75)
    save_cuts(cuts, path)

    assert load_cuts(path) == cuts
    with pytest.raises(FileExistsError):
        save_cuts(TierCuts(1, 62, 0.5, 0.9), path)
    assert load_cuts(path) == cuts
