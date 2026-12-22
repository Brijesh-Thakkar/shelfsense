"""Gate G2 says what the PRD says, and cannot be loosened without a failing test."""

from pathlib import Path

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
