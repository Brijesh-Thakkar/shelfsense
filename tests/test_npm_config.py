"""npm must never run a package's install scripts, on a laptop or in CI (SEC-23)."""

import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_install_scripts_are_blocked() -> None:
    assert "ignore-scripts=true" in (ROOT / ".npmrc").read_text().splitlines()


def test_no_package_is_allowed_to_run_scripts() -> None:
    allowed = json.loads((ROOT / "package.json").read_text())["allowScripts"]
    assert not any(allowed.values())
