"""An accepted finding needs a reason and a review date within 30 days (PRD section 11)."""

import os
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from accepted_findings import read

ROOT = Path(__file__).parents[1]
TODAY = date(2026, 12, 23)
GOOD = {
    "id": "CVE-2000-1",
    "purls": "[pkg:pypi/thing]",
    "statement": "No fix, and we cannot reach it.",
    "expired_at": "2027-01-20",
}


def written(**changes: str | None) -> str:
    """A list with one entry: the good one, with some fields changed, or left out with None."""
    fields = {name: value for name, value in (GOOD | changes).items() if value is not None}
    return "vulnerabilities:\n  - " + "\n    ".join(f"{k}: {v}" for k, v in fields.items())


def test_a_good_entry_is_accepted() -> None:
    assert read(written(), TODAY) == (["CVE-2000-1"], [])


def test_an_entry_for_another_language_is_not_given_to_pip_audit() -> None:
    assert read(written(purls="[pkg:npm/thing]"), TODAY) == ([], [])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"expired_at": "2026-12-22"}, "expired on 2026-12-22"),
        ({"expired_at": "2026-12-23"}, "expired on 2026-12-23"),
        ({"expired_at": None}, "no expired_at date"),
        ({"expired_at": "soon"}, "no expired_at date"),
        ({"expired_at": "2027-01-23"}, "more than 30 days ahead"),
        ({"statement": None}, "no statement"),
        ({"statement": '" "'}, "no statement"),
        ({"purls": None}, "every package"),
        ({"purls": "[]"}, "every package"),
        ({"expires": "2027-01-20"}, "unknown field expires"),
        ({"id": None}, "has no id"),
    ],
)
def test_a_bad_entry_is_refused(changes: dict[str, str | None], message: str) -> None:
    accepted, problems = read(written(**changes), TODAY)
    assert accepted == []
    assert len(problems) == 1
    assert message in problems[0]


@pytest.mark.parametrize("end", ["2026-12-24", "2027-01-22"])
def test_the_first_and_last_allowed_dates(end: str) -> None:
    assert read(written(expired_at=end), TODAY)[1] == []


def test_one_bad_entry_is_found_among_good_ones() -> None:
    second = written(id="CVE-2000-2", statement=None).removeprefix("vulnerabilities:")
    accepted, problems = read(written() + second, TODAY)
    assert accepted == ["CVE-2000-1"]
    assert problems == ["CVE-2000-2: no statement that says why it is accepted"]


@pytest.mark.parametrize("text", ["", "misconfigurations: []", f"{written()}\nsecrets: []"])
def test_other_sections_are_refused(text: str) -> None:
    """Trivy would obey them, and nothing would check their dates."""
    assert read(text, TODAY)[1] == ["the list must have one section, vulnerabilities, and no other"]


def audit(root: Path, text: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the real `make audit-python` with a fake uv. Also returns each call of pip-audit."""
    (root / "scripts").mkdir()
    shutil.copy(ROOT / "Makefile", root)
    shutil.copy(ROOT / "scripts" / "accepted_findings.py", root / "scripts")
    (root / ".trivyignore.yaml").write_text(text)
    fake = root / "uv"
    fake.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f'*accepted_findings.py*) for last; do :; done; exec "{sys.executable}" '
        'scripts/accepted_findings.py "$last";;\n'
        '*" pip-audit "*) echo "$*" >> calls;;\n'
        "esac\n"
    )
    fake.chmod(0o755)
    env = os.environ | {"PATH": f"{root}:{os.environ['PATH']}"}
    result = subprocess.run(
        ["make", "audit-python"], cwd=root, env=env, capture_output=True, text=True, check=False
    )
    calls = root / "calls"
    return result, calls.read_text().splitlines() if calls.exists() else []


def in_days(days: int) -> str:
    return str(datetime.now(UTC).date() + timedelta(days=days))


def test_make_passes_the_entry_to_pip_audit(tmp_path: Path) -> None:
    result, calls = audit(tmp_path, written(expired_at=in_days(20)))
    assert result.returncode == 0, result.stderr
    ours, scanners = calls
    assert "--ignore-vuln CVE-2000-1 " in ours
    # The scanners do not use the package, so the finding is not accepted there.
    assert "--ignore-vuln" not in scanners


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"expired_at": in_days(-1)}, "expired on"),
        ({"expired_at": None}, "no expired_at date"),
        ({"expired_at": in_days(40)}, "more than 30 days ahead"),
        ({"statement": None}, "no statement"),
    ],
)
def test_make_stops_at_a_bad_list(
    tmp_path: Path, changes: dict[str, str | None], message: str
) -> None:
    result, calls = audit(tmp_path, written(**({"expired_at": in_days(20)} | changes)))
    assert result.returncode != 0
    assert ".trivyignore.yaml: CVE-2000-1: " in result.stderr
    assert message in result.stderr
    assert calls == []


def test_trivy_reads_the_same_list() -> None:
    plan = subprocess.run(
        ["make", "--dry-run", "scan-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert "--ignorefile .trivyignore.yaml" in plan.stdout
