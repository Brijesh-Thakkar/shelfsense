"""The report of the judge, on synthetic data."""

import re
from dataclasses import replace
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.gates.settings import load_gate_settings
from shelfsense_pipeline.judge.bootstrap import Score, StoreBootstrap
from shelfsense_pipeline.judge.copies import REALISTIC
from shelfsense_pipeline.judge.report import Page, hour_groups, render, with_interval
from shelfsense_pipeline.judge.results import Plan, Results, judge
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.profile.settings import DaySpan
from shelfsense_pipeline.profile.tiers import load_cuts
from shelfsense_pipeline.recovery.settings import RecoverySettings, load_recovery_settings
from shelfsense_pipeline.synthetic.generate import Dataset

CONFIG = Path(__file__).parents[2] / "config"
GATES = load_gate_settings(CONFIG / "gates.yaml")
SETTINGS = load_judge_settings(CONFIG / "judge.yaml")
RECOVERY = load_recovery_settings(CONFIG / "recovery.yaml")
DAY_ONE = date(2024, 3, 28)
PLAN = Plan(DAY_ONE, RECOVERY.tuning_days, SETTINGS.cutoffs["tuning"])


@pytest.fixture(scope="module")
def results(
    tiny: Dataset, quick: RecoverySettings, tmp_path_factory: pytest.TempPathFactory
) -> Results:
    folder = tmp_path_factory.mktemp("judge")
    cuts = load_cuts(CONFIG / "tiers.yaml")
    return judge(tiny.train.lazy(), PLAN, folder, SETTINGS, quick, cuts, 6)


@pytest.fixture(scope="module")
def page(results: Results) -> str:
    stores = results.truth[REALISTIC]["store_id"]
    bootstrap = StoreBootstrap.draw(stores, replace(GATES.bootstrap, minimum_stores=2), 0.95)
    return render(Page(results, PLAN, "tuning", "abc", "def", GATES, SETTINGS, RECOVERY, bootstrap))


def test_the_report_has_every_part_and_names_the_days_of_every_table(page: str) -> None:
    for part in (
        "# Demand recovery: scores on the tuning days",
        "## Realistic hiding",
        "## Random hiding",
        "not comparable with these",
        "## Full-day stockouts",
        "## The methods against each other",
        "| realistic | R2 minus R1 |",
        "R0, R1 and R3 give none",
        "| realistic | R2 minus R3 |",
        " in R3. Each method",
        "Gate G2 is not judged here",
        "## In-stock days lean towards low demand",
        "### Busy days are hidden more often",
        "### By demand tier: realistic hiding",
        "### By hours hidden: random hiding",
        "### By first-level category: full-day hiding",
        "without discount 0",
        "no flag in hours 6 to 21",
    ):
        assert part in page
    blocks = page.split("\n\n")
    for place, block in enumerate(blocks):
        if block.startswith("| "):
            near = " ".join(blocks[max(0, place - 2) : place]) + block
            assert re.search("days 43 to 62", near, re.IGNORECASE), block[:80]
    assert "nan" not in page.lower()


def test_an_interval_is_shown_only_when_there_is_one() -> None:
    assert with_interval(Score(0.351, 0.34, 0.36)) == "35.1% (34.0% to 36.0%)"
    assert with_interval(Score(0.02, -0.01, 0.05), sign=True) == "+2.0% (-1.0% to +5.0%)"
    assert with_interval(Score(0.351)) == "35.1%"
    assert with_interval(Score(None)) == "none"


def test_the_groups_of_hidden_hours_cover_a_day_without_overlap() -> None:
    groups = hour_groups(SETTINGS.hours_hidden_groups)
    hours = pl.DataFrame({"hidden_hours": range(1, 25)})

    assert list(groups) == ["1 to 4", "5 to 8", "9 to 12", "13 to 16", "17 to 24"]
    assert (hours.select(pl.sum_horizontal(groups.values())).to_series() == 1).all()
    assert DaySpan(43, 62) == PLAN.span
