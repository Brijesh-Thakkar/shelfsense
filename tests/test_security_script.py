"""`make security` must report a scanner that could not run as skipped, never as passed."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "security.sh"
TARGETS = [
    "scan-secrets",
    "scan-workflows",
    "scan-code",
    "audit-python",
    "audit-node",
    "scan-files",
]


def run_script(
    root: Path, *, failing: str = "none", unreachable: str = "none"
) -> tuple[int, dict[str, str]]:
    """Run the script with a fake `make` and `curl`. Returns its exit code and the summary."""
    (root / "scripts").mkdir()
    shutil.copy(SCRIPT, root / "scripts")
    for name, body in {
        "make": f'case "$*" in *{failing}*) exit 2;; esac',
        "curl": f'case "$*" in *{unreachable}*) exit 7;; esac',
    }.items():
        fake = root / name
        fake.write_text(f"#!/bin/sh\n{body}\n")
        fake.chmod(0o755)
    env = os.environ | {"PATH": f"{root}:{os.environ['PATH']}", "MAKE": "make"}
    result = subprocess.run(
        [root / "scripts" / "security.sh"], env=env, capture_output=True, text=True, check=False
    )
    lines = result.stdout.split("=== Summary\n")[1].splitlines()[:-1]
    summary = {line.split()[1].rstrip(":"): line.split()[0] for line in lines}
    return result.returncode, summary


def test_all_pass_but_codeql_is_skipped(tmp_path: Path) -> None:
    code, summary = run_script(tmp_path)
    assert code == 0
    assert summary == dict.fromkeys(TARGETS, "passed") | {"codeql": "SKIPPED"}


@pytest.mark.parametrize("target", TARGETS)
def test_one_failure_fails_the_whole_run(tmp_path: Path, target: str) -> None:
    code, summary = run_script(tmp_path, failing=target)
    assert code != 0
    assert summary[target] == "FAILED"
    assert list(summary.values()).count("passed") == len(TARGETS) - 1


def test_an_unreachable_service_is_skipped(tmp_path: Path) -> None:
    code, summary = run_script(tmp_path, unreachable="semgrep.dev")
    assert code == 0
    assert summary["scan-code"] == "SKIPPED"
    assert summary["audit-python"] == "passed"
