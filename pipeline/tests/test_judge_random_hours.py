"""Random hiding follows the masks of the official code."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from shelfsense_pipeline.judge.random_hours import hide_blocks, hide_parts, random_hours
from shelfsense_pipeline.judge.settings import load_judge_settings

SETTINGS = load_judge_settings(Path(__file__).parents[2] / "config" / "judge.yaml").random_hours
SERIES = 4000


def rng() -> np.random.Generator:
    return np.random.default_rng(1)


def test_a_part_reaches_opening_or_closing_and_has_a_possible_length() -> None:
    hidden = hide_parts(np.ones((30, SERIES), dtype=np.bool_), 16, SETTINGS, rng()).reshape(-1, 16)
    touched = hidden[hidden.any(axis=1)]

    assert len(touched) / len(hidden) == pytest.approx(SETTINGS.missing_rate, abs=0.01)
    # One block of hours, never one in the middle of the day.
    assert (np.abs(np.diff(touched.astype(int), axis=1)).sum(axis=1) <= 1).all()
    late, early = touched[~touched[:, 0]], touched[~touched[:, -1]]
    # A start from 0 to 10 hides 6 to 16 hours until closing, or 7 to 16 from opening.
    assert set(late.sum(axis=1)) == set(range(6, 16))
    assert set(early.sum(axis=1)) == set(range(7, 16))
    # All 16 hours: 1 of 11 starts until closing, and 2 of 11 from opening.
    assert touched.all(axis=1).mean() == pytest.approx(1.5 / 11, abs=0.01)


def test_blocks_are_whole_days_inside_a_run_of_in_stock_days() -> None:
    always = replace(SETTINGS, missing_rate=1, block_chance=1, shortest_block=4, longest_block=4)
    full = np.ones((9, 2), dtype=np.bool_)
    full[5, 1] = False

    hidden = hide_blocks(full, always, rng())

    # Blocks may end from the sixth day on. A length of 4 hides the 3 days before the last one,
    # and needs 5 in-stock days in a row.
    assert hidden[:, 0].tolist() == [False, False, True, True, True, True, True, True, False]
    assert not hidden[:, 1].any()


def test_blocks_are_as_rare_as_in_the_official_code() -> None:
    hidden = hide_blocks(np.ones((9, 100_000), dtype=np.bool_), SETTINGS, rng())

    # Only day 9 can end a block, with a chance of 0.3 / 10. Lengths 3 to 7 hide 2 to 6 days.
    assert hidden[7].mean() == pytest.approx(0.03, abs=0.002)
    assert hidden[2].mean() == pytest.approx(0.03 / 5, abs=0.001)
    assert not hidden[[0, 1, 8]].any()


def test_only_in_stock_days_are_touched_and_only_from_6_to_21() -> None:
    flagged = np.random.default_rng(2).random((30, 500, 24)) < 0.02

    gone = random_hours(flagged, SETTINGS, rng())

    out = flagged[:, :, 6:22].any(axis=2)
    assert gone.any()
    assert not gone[out].any()
    assert not gone[:, :, :6].any() and not gone[:, :, 22:].any()
