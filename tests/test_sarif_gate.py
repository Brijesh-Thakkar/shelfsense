"""The gate must fail on high findings, and must never pass because a report is missing (SEC-27)."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

GATE = Path(__file__).parents[1] / "scripts" / "sarif_gate.py"


def run_gate(target: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, GATE, target], capture_output=True, text=True, check=False
    )


def report(folder: Path, rule: dict[str, Any], result: dict[str, Any], *, extension: bool) -> Path:
    component = {"name": "x", "rules": [{"id": "r1"} | rule]}
    tool = (
        {"driver": {"name": "x"}, "extensions": [component]} if extension else {"driver": component}
    )
    finding = {"ruleId": "r1", "message": {"text": "found it"}} | result
    file = folder / "report.sarif"
    file.write_text(json.dumps({"runs": [{"tool": tool, "results": [finding]}]}))
    return file


def score(value: str) -> dict[str, Any]:
    return {"properties": {"security-severity": value}}


@pytest.mark.parametrize("extension", [False, True])
@pytest.mark.parametrize(
    ("rule", "result", "expected"),
    [
        (score("9.8"), {}, 1),
        (score("7.0"), {}, 1),
        (score("6.9"), {}, 0),
        (score("6.9"), {"level": "error"}, 0),
        (score("7.0"), {"level": "note"}, 1),
        ({}, {"level": "error"}, 1),
        ({}, {"level": "warning"}, 0),
        ({}, {}, 0),
        ({"defaultConfiguration": {"level": "error"}}, {}, 1),
    ],
)
def test_severity(
    tmp_path: Path, rule: dict[str, Any], result: dict[str, Any], expected: int, *, extension: bool
) -> None:
    outcome = run_gate(report(tmp_path, rule, result, extension=extension))
    assert outcome.returncode == expected, outcome.stderr
    assert "found it" in outcome.stdout


def test_a_folder_is_searched(tmp_path: Path) -> None:
    report(tmp_path, score("9.0"), {}, extension=False)
    assert run_gate(tmp_path).returncode == 1


def test_no_findings_pass(tmp_path: Path) -> None:
    file = tmp_path / "empty.sarif"
    file.write_text(json.dumps({"runs": [{"tool": {"driver": {"name": "x"}}, "results": []}]}))
    assert run_gate(file).returncode == 0


def test_a_missing_report_fails(tmp_path: Path) -> None:
    assert run_gate(tmp_path).returncode != 0
    assert run_gate(tmp_path / "missing.sarif").returncode != 0


def test_a_broken_report_fails(tmp_path: Path) -> None:
    file = tmp_path / "broken.sarif"
    file.write_text("{")
    assert run_gate(file).returncode != 0
