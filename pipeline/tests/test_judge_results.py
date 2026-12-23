"""The whole judge on synthetic data."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.gates.settings import load_gate_settings
from shelfsense_pipeline.judge.copies import PROTOCOLS
from shelfsense_pipeline.judge.results import Plan, Results, judge
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.profile.tiers import load_cuts
from shelfsense_pipeline.recovery.recover import METHODS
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


def test_the_cutoffs_are_the_weeks_of_the_decision() -> None:
    assert SETTINGS.cutoffs == {"tuning": [49, 56, 62], "judging": [69, 76, 83, 90]}
    Plan(DAY_ONE, RECOVERY.judging_days, SETTINGS.cutoffs["judging"])
    for wrong in ([49, 56], [56, 49, 62], [42, 62], [49, 63]):
        with pytest.raises(ValueError, match="the cutoffs must rise"):
            Plan(DAY_ONE, RECOVERY.tuning_days, wrong)


def test_every_method_is_scored_on_the_same_hidden_tuning_days(results: Results) -> None:
    assert results.scored.keys() == PROTOCOLS.keys()
    for scored in results.scored.values():
        assert scored.keys() == METHODS.keys()
        answers = ("recovered", "lower", "upper")
        first, *others = [days.drop(answers) for days in scored.values()]
        assert first.height > 0
        assert all(other.equals(first) for other in others)
        assert first["dt"].is_between(PLAN.date_of(43), PLAN.date_of(62)).all()
        assert (first["hidden_hours"] > 0).all()


def test_later_days_change_no_score(
    tiny: Dataset, quick: RecoverySettings, results: Results, tmp_path: Path
) -> None:
    known = tiny.train.lazy().filter(pl.col("dt") <= "2024-05-28")
    cuts = load_cuts(CONFIG / "tiers.yaml")

    again = judge(known, PLAN, tmp_path, SETTINGS, quick, cuts, 6)

    for protocol, scored in results.scored.items():
        for method, days in scored.items():
            assert again.scored[protocol][method].equals(days)
