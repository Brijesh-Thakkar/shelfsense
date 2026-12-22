"""The commands behind `make list-features` and `make measure-features`."""

from pathlib import Path

import pytest
from shelfsense_pipeline.features.__main__ import main
from shelfsense_pipeline.synthetic.generate import Dataset

ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def test_the_list_names_every_feature_and_the_total(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list"]) == 0

    shown = capsys.readouterr().out
    assert "  demand_lag_0d: Demand on as_of.\n" in shown
    assert shown.splitlines()[-1].endswith("features, at most 60 allowed")


def test_measuring_builds_every_training_row_and_saves_nothing(
    tiny: Dataset, tiny_folder: Path, tiny_manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(tiny_folder.iterdir())
    series = tiny.train.select("store_id", "product_id").n_unique()

    assert main(["measure", "--manifest", str(tiny_manifest), "--raw", str(tiny_folder)]) == 0

    shown = capsys.readouterr().out
    assert f"Built {series * 77:,} rows with" in shown
    assert "peak memory:" in shown
    assert sorted(tiny_folder.iterdir()) == before


def test_missing_data_is_one_clear_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["measure", "--raw", str(tmp_path)]) == 1

    assert capsys.readouterr().err.startswith("Stopped: Refused to open")
