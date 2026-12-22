"""A fact with several readings passes only through a reading that really matches."""

from shelfsense_pipeline.profile.check import CheckedFact
from shelfsense_pipeline.profile.settings import Rounded

PUBLISHED = Rounded(50.0, 1, "%")


def test_the_matching_reading_is_named() -> None:
    fact = CheckedFact("some fact", PUBLISHED, {"first": 0.4, "second": 0.5004})

    assert fact.passed
    assert fact.matching == ["second"]


def test_a_fact_fails_when_no_reading_matches() -> None:
    fact = CheckedFact("some fact", PUBLISHED, {"first": 0.4, "second": 0.5006})

    assert not fact.passed
    assert fact.matching == []
