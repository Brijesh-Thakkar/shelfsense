"""The installed package must be the one in this folder, at the declared version."""

import tomllib
from pathlib import Path

import shelfsense_pipeline


def test_version_matches_pyproject() -> None:
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]

    assert shelfsense_pipeline.__version__ == declared
