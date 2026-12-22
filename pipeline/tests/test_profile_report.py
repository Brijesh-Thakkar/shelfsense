"""How facts are written in the profile."""

from shelfsense_pipeline.profile.check import CheckedFact
from shelfsense_pipeline.profile.report import facts_table, markdown_table, several_readings
from shelfsense_pipeline.profile.settings import Rounded

PUBLISHED = Rounded(50.0, 1, "%")


def test_a_table_is_plain_markdown() -> None:
    assert markdown_table(["a", "b"], [("x", 1)]) == "| a | b |\n| --- | ---: |\n| x | 1 |"


def test_every_reading_is_shown_with_its_own_result() -> None:
    facts = {"some": CheckedFact("Some fact", PUBLISHED, {"first": 0.4, "second": 0.50041})}

    lines = facts_table(facts).splitlines()

    assert lines[2] == "| Some fact | first | 50.0% | 40.000% | does not match |"
    assert lines[3] == "| Some fact | second | 50.0% | 50.041% | pass |"
    assert "The one that matches is: second." in next(several_readings(facts))


def test_a_fact_without_a_matching_reading_fails_on_every_line() -> None:
    facts = {"some": CheckedFact("Some fact", PUBLISHED, {"first": 0.4, "second": 0.6})}

    assert facts_table(facts).count("| FAIL |") == 2
    assert "The one that matches is: none of them." in next(several_readings(facts))
