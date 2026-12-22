"""The commands behind `make data` and `make validate-data`."""

from pathlib import Path

import pytest
from shelfsense_pipeline.dataset.__main__ import main

CONFIG = str(Path(__file__).parents[2] / "config" / "data.yaml")


def test_correct_files_are_not_downloaded_again(
    tiny_folder: Path, tiny_manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = ["--manifest", str(tiny_manifest), "--raw", str(tiny_folder), "--config", CONFIG]

    assert main(["download", *options]) == 0

    assert capsys.readouterr().out.count("already here and correct") == 2


def test_a_problem_is_one_clear_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "manifest.json"
    bad.write_text("{}", encoding="utf-8")

    assert main(["download", "--manifest", str(bad), "--config", CONFIG]) == 1

    assert capsys.readouterr().err.startswith("Stopped: manifest: missing fields")
