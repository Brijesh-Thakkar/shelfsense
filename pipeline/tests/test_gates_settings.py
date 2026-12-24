"""The gates say what the PRD says, and cannot be loosened without a failing test."""

from dataclasses import replace
from pathlib import Path

import pytest
from shelfsense_pipeline.forecast.run import MODELS
from shelfsense_pipeline.gates.settings import load_gate_settings
from shelfsense_pipeline.recovery.recover import METHODS

ROOT = Path(__file__).parents[2]


def test_gate_g2_is_the_gate_of_the_prd() -> None:
    gate = load_gate_settings(ROOT / "config" / "gates.yaml").g2

    assert (gate.confidence, gate.largest_wpe) == (0.95, 0.05)
    assert gate.beats == ["r0", "r1"]
    assert METHODS.keys() >= set(gate.beats)
    prd = (ROOT / "docs" / "PRD.md").read_text(encoding="utf-8")
    assert f"**G2 Recovery:** {gate.rule[0].lower()}{gate.rule[1:]}" in prd


def test_gate_g3_is_the_gate_of_the_prd() -> None:
    gate = load_gate_settings(ROOT / "config" / "gates.yaml").g3

    assert (gate.model, gate.beats, gate.confidence) == ("m1", ["b1", "b2"], 0.95)
    assert (gate.coverage.min, gate.coverage.max) == (0.77, 0.83)
    assert (gate.group_coverage.min, gate.group_coverage.max) == (0.7, 0.9)
    assert (gate.wpe.min, gate.wpe.max, gate.group_rows) == (-0.03, 0.05, 1000)
    prd = (ROOT / "docs" / "PRD.md").read_text(encoding="utf-8")
    beats, *others = gate.rule.split(". ")
    # The PRD says "in the same way" as G2, which is the interval that excludes zero.
    assert beats.startswith("M1 beats B1 and B2 on pinball loss")
    assert "the chosen model beats B1 and B2 on pinball loss in the same way" in prd
    assert ". ".join(others) in prd


def test_the_demand_check_is_as_it_was_set_before_any_score() -> None:
    check = load_gate_settings(ROOT / "config" / "gates.yaml").demand_check

    assert (check.model, check.beats, check.less_biased_than) == ("m1", ["b1", "b2"], "b2")
    assert (check.confidence, check.coverage.min, check.coverage.max) == (0.95, 0.75, 0.85)
    weights = check.weights
    assert (weights.scale_of, weights.smallest_scale) == (["b2", "m1"], 0.05)
    assert weights.largest_weight == 20
    assert set(MODELS) >= {check.model, *check.beats, *weights.scale_of}


@pytest.mark.parametrize(
    "change", [{"scale_of": []}, {"smallest_scale": 0}, {"largest_weight": 0.5}]
)
def test_weights_that_cannot_work_are_refused(change: dict[str, object]) -> None:
    weights = load_gate_settings(ROOT / "config" / "gates.yaml").demand_check.weights

    with pytest.raises(ValueError, match="weights need a scale"):
        replace(weights, **change)  # type: ignore[arg-type]
