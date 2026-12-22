"""The API runs on a small host, so it must never install training libraries (PRD section 10)."""

import tomllib
from pathlib import Path

LOCK = Path(__file__).parents[1] / "uv.lock"
TRAINING = {"lightgbm", "scipy", "polars"}


def installed_with(package: str) -> set[str]:
    """The package and everything it pulls in, read from the lock file."""
    locked = tomllib.loads(LOCK.read_text(encoding="utf-8"))["package"]
    needs = {
        entry["name"]: {need["name"] for need in entry.get("dependencies", [])} for entry in locked
    }
    found: set[str] = set()
    waiting = {package}
    while waiting:
        name = waiting.pop()
        found.add(name)
        waiting |= needs[name] - found
    return found


def test_only_the_pipeline_gets_training_libraries() -> None:
    assert installed_with("shelfsense-pipeline") >= TRAINING
    assert not installed_with("shelfsense-api") & TRAINING
