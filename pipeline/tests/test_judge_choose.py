"""The choices of R1 and R2, on synthetic data."""

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.judge.choose import (
    Option,
    Tried,
    Value,
    bias_table,
    pick,
    try_hourly,
    try_options,
)
from shelfsense_pipeline.judge.copies import PROTOCOLS, REALISTIC, Copy, Task
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.judge.weekly import recover_weekly
from shelfsense_pipeline.recovery import hourly
from shelfsense_pipeline.recovery.settings import RecoverySettings, load_recovery_settings
from shelfsense_pipeline.synthetic.generate import Dataset

CONFIG = Path(__file__).parents[2] / "config"
SETTINGS = load_recovery_settings(CONFIG / "recovery.yaml")
DAY_ONE, FIRST, LAST = date(2024, 3, 28), date(2024, 5, 9), date(2024, 5, 28)
CUTOFFS = [date(2024, 5, 15), LAST]


@pytest.fixture(scope="module")
def copy(tiny: Dataset, tmp_path_factory: pytest.TempPathFactory) -> Copy:
    folder = tmp_path_factory.mktemp("choose")
    settings = load_judge_settings(CONFIG / "judge.yaml")
    return PROTOCOLS[REALISTIC](Task(tiny.train.lazy(), DAY_ONE, FIRST, LAST, folder, settings))


@pytest.fixture(scope="module")
def tried(copy: Copy) -> Tried:
    return try_options(copy.rows, CUTOFFS, SETTINGS)


def test_every_allowed_choice_is_tried_for_both_methods(tried: Tried) -> None:
    exposures = SETTINGS.allowed_last_hour_exposures

    assert set(tried.answers) == {
        *(Option("r1", exposure) for exposure in exposures),
        *(Option("r2", exposure, by_tier) for exposure in exposures for by_tier in (True, False)),
    }
    heights = {answers.height for answers in tried.answers.values()}
    assert len(heights) == 1


@pytest.mark.parametrize("method", ["r1", "r2"])
def test_the_frozen_settings_give_the_same_answers_as_their_option(
    copy: Copy, tried: Tried, method: str
) -> None:
    """So the scores of a choice are those of the method that is used afterwards."""
    by_tier = SETTINGS.r2.trust_by_tier if method == "r2" else None
    option = Option(method, SETTINGS.exposure_of(method), by_tier)

    assert recover_weekly(copy.rows, CUTOFFS, method, SETTINGS).equals(tried.answers[option])


def test_every_choice_of_r3_is_tried_and_exposures_share_their_models(
    copy: Copy, quick: RecoverySettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained: list[float] = []

    def spy(*arguments: Any) -> Any:
        trained.append(arguments[-1].tweedie_power)
        return real(*arguments)

    real = hourly.train
    monkeypatch.setattr(hourly, "train", spy)
    found = try_hourly(copy.rows, CUTOFFS, quick)

    powers, exposures = quick.r3.allowed_tweedie_powers, quick.allowed_last_hour_exposures
    assert set(found) == {
        Option("r3", exposure, power=power) for exposure in exposures for power in powers
    }
    # Four blocks up to day 49 and six up to day 62, once for each power.
    assert [trained.count(power) for power in powers] == [10, 10, 10]
    frozen = Option("r3", quick.exposure_of("r3"), power=quick.r3.tweedie_power)
    assert recover_weekly(copy.rows, CUTOFFS, "r3", quick).equals(found[frozen])


def test_the_lowest_wape_wins_unless_a_close_one_is_less_biased() -> None:
    a, b, c = (Option("r1", exposure) for exposure in (0.5, 0.75, 1))

    assert pick({a: Value(0.20, 0.09), b: Value(0.21, 0), c: Value(0.22, 0)}, 0.001) == a
    assert pick({a: Value(0.20, 0.09), b: Value(0.2009, -0.02), c: Value(0.22, 0)}, 0.001) == b


def test_the_bias_is_worked_out_on_all_days_without_a_flag() -> None:
    key = {
        "store_id": [1] * 4,
        "product_id": [1] * 4,
        "dt": [date(2024, 5, day) for day in range(1, 5)],
    }
    truth = pl.DataFrame(
        {
            **key,
            "never_flagged": [True, True, True, False],
            "hidden_hours": [5, 0, 0, 5],
            "tier": ["low", "low", "high", "high"],
            "truth": [4.0, 1.0, 1.0, 100.0],
        }
    )
    expected = pl.DataFrame({**key, "expected": [2.0, 2.0, 2.0, 2.0]})

    found = bias_table(truth, expected)

    lines = dict(zip(found["group"], found["bias"], strict=True))
    assert lines["all days with no flag"] == 0
    assert lines["hidden by the judge"] == -0.5
    assert lines["not hidden"] == 1
    assert lines["high demand"] == 1
    assert np.isnan(lines["medium demand"])
