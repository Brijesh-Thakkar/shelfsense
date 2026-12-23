"""Check the list of accepted findings, and print its Python entries as options for pip-audit.

Usage: python scripts/accepted_findings.py .trivyignore.yaml

Trivy accepts an entry without a date for ever, and pip-audit knows no dates at all. So this is
where PRD section 11 is enforced: a reason, and a review date at most 30 days ahead.
"""

import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

LONGEST = timedelta(days=30)
FIELDS = {"id", "purls", "statement", "expired_at"}
PYTHON = "pkg:pypi/"


def problems_of(entry: dict[str, Any], today: date) -> list[str]:
    """Everything that is wrong with one entry."""
    found = [f"unknown field {field}" for field in sorted(entry.keys() - FIELDS)]
    packages = entry.get("purls")
    if not isinstance(packages, list) or not packages:
        found.append("no purls, so it would hold for every package")
    if not str(entry.get("statement") or "").strip():
        found.append("no statement that says why it is accepted")
    end = entry.get("expired_at")
    # A date with a time is a `datetime`, which is also a `date`.
    if type(end) is not date:
        found.append("no expired_at date, written like 2027-01-20")
    elif end <= today:
        # The day itself counts as expired, as it does in Trivy.
        found.append(f"expired on {end}. Fix it, or review its decision record")
    elif end - today > LONGEST:
        found.append(f"expired_at {end} is more than {LONGEST.days} days ahead")
    return found


def read(text: str, today: date) -> tuple[list[str], list[str]]:
    """The IDs of the accepted findings in Python packages, and every problem in the list."""
    content = yaml.safe_load(text)
    if not isinstance(content, dict) or content.keys() != {"vulnerabilities"}:
        return [], ["the list must have one section, vulnerabilities, and no other"]
    accepted: list[str] = []
    problems: list[str] = []
    for entry in content["vulnerabilities"] or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            problems.append(f"an entry has no id: {entry}")
            continue
        found = problems_of(entry, today)
        problems += [f"{entry['id']}: {problem}" for problem in found]
        if not found and any(str(package).startswith(PYTHON) for package in entry["purls"]):
            accepted.append(entry["id"])
    return accepted, problems


def main(file: Path) -> int:
    # Trivy compares with the time in UTC.
    accepted, problems = read(file.read_text(encoding="utf-8"), datetime.now(UTC).date())
    for problem in problems:
        print(f"{file}: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(" ".join(f"--ignore-vuln {finding}" for finding in accepted))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
