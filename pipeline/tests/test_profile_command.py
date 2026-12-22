"""The commands behind `make tiers` and `make profile`, run on synthetic files."""

import shutil
from pathlib import Path

import pytest
from shelfsense_pipeline.profile.__main__ import main
from shelfsense_pipeline.profile.tiers import load_cuts

ROOT = Path(__file__).parents[2]


@pytest.fixture
def options(
    tmp_path: Path, tiny_folder: Path, tiny_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Options for a run whose raw folder has no eval.parquet, so opening it would fail."""
    monkeypatch.chdir(ROOT)
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(tiny_folder / "train.parquet", raw)
    tiers = tmp_path / "tiers.yaml"
    return ["--manifest", str(tiny_manifest), "--raw", str(raw), "--tiers", str(tiers)]


def test_the_tiers_are_saved_once(
    options: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["tiers", *options]) == 0
    saved = load_cuts(tmp_path / "tiers.yaml")
    assert (saved.first_day, saved.last_day) == (1, 62)
    assert 0 < saved.low_max < saved.medium_max

    assert main(["tiers", *options]) == 1

    assert capsys.readouterr().err.startswith("Stopped:")
    assert load_cuts(tmp_path / "tiers.yaml") == saved
