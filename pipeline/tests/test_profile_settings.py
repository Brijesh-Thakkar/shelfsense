"""The published facts and how a measured number is compared with them."""

from pathlib import Path

import pytest
from shelfsense_pipeline.profile.settings import Between, DaySpan, Rounded, load_profile_settings

CONFIG = Path(__file__).parents[2] / "config" / "profile.yaml"


@pytest.mark.parametrize(
    ("measured", "passes"), [(0.1985001, True), (0.1994, True), (0.1996, False), (0.19, False)]
)
def test_a_fact_passes_when_it_rounds_to_the_published_value(measured: float, passes: bool) -> None:
    assert Rounded(19.9, 1, "%").matches(measured) is passes


@pytest.mark.parametrize(("measured", "passes"), [(0, False), (1, True), (100, True), (101, False)])
def test_a_fact_published_as_about_has_a_range(measured: float, passes: bool) -> None:
    assert Between(1, 100).matches(measured) is passes


def test_published_values_keep_their_decimals() -> None:
    assert str(Rounded(4.0, 1, "%")) == "4.0%"
    assert str(Between(0.35, 0.45, "%")) == "0.35 to 0.45%"


def test_the_folds_are_the_four_weeks_of_the_prd() -> None:
    settings = load_profile_settings(CONFIG)

    assert [(fold.first, fold.last) for fold in settings.validation_folds] == [
        (63, 69),
        (70, 76),
        (77, 83),
        (84, 90),
    ]
    assert settings.last_week == DaySpan(84, 90)


def test_a_span_includes_both_ends() -> None:
    assert DaySpan(2, 3).of(["a", "b", "c", "d"]) == ["b", "c"]


@pytest.mark.parametrize("name", ["decimals:", "first_week:", "high:"])
def test_a_misspelt_setting_is_rejected(tmp_path: Path, name: str) -> None:
    bad = tmp_path / "bad.yaml"
    text = CONFIG.read_text(encoding="utf-8").replace(name, f"x_{name}")
    bad.write_text(text, encoding="utf-8")

    with pytest.raises((TypeError, KeyError)):
        load_profile_settings(bad)
