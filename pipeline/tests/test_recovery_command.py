"""The commands behind `make recover`, `make recover-pattern` and `make recover-nights`."""

from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.recovery.__main__ import main
from shelfsense_pipeline.recovery.method import RECOVERED
from shelfsense_pipeline.synthetic.generate import Dataset

ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


@pytest.fixture
def files(tiny_folder: Path, tiny_manifest: Path) -> list[str]:
    return ["--manifest", str(tiny_manifest), "--raw", str(tiny_folder)]


def test_recover_prints_a_summary_and_saves_nothing(
    tiny: Dataset, tiny_folder: Path, files: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(tiny_folder.iterdir())
    series = tiny.train.select("store_id", "product_id").n_unique()

    assert main(["recover", "--method", "r1", "--cutoff", "62", *files]) == 0

    shown = capsys.readouterr().out
    assert f"Method r1, days 1 to 62: {series * 62:,} rows" in shown
    for part in ("rows changed:", "average recovered demand:", "scaled:", "peak of"):
        assert part in shown
    assert sorted(tiny_folder.iterdir()) == before


def test_r0_changes_no_row(files: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["recover", "--method", "r0", "--cutoff", "62", *files]) == 0

    assert "rows changed: 0.00%" in capsys.readouterr().out


def test_the_table_is_saved_only_when_asked(files: list[str], tmp_path: Path) -> None:
    out = tmp_path / "recovered.parquet"

    assert main(["recover", "--cutoff", "10", "--out", str(out), *files]) == 0

    assert pl.read_parquet_schema(out) == RECOVERED


def test_a_file_that_git_would_not_ignore_is_refused(
    files: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "recovered.csv"

    assert main(["recover", "--cutoff", "10", "--out", str(out), *files]) == 1

    assert "must end in .parquet" in capsys.readouterr().err
    assert not out.exists()


def test_the_pattern_is_shown_for_the_largest_categories(
    files: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["pattern", "--cutoff", "62", "--categories", "2", *files]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[1].count("category") == 2
    hours = [line.split() for line in lines[3:27]]
    assert [int(line[0]) for line in hours] == list(range(24))
    for column in range(1, 5):
        total = sum(float(line[column].rstrip("%")) for line in hours)
        assert total == pytest.approx(100, abs=0.2)


def test_the_night_report_compares_two_runs(
    files: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["nights", "--cutoff", "62", *files]) == 0

    shown = capsys.readouterr().out
    assert "B: hours 0, 1, 2, 3, 4, 5 always count as observed" in shown
    assert shown.count("where the recovered value came from") == 2


@pytest.mark.parametrize("day", ["0", "91"])
def test_only_training_days_can_be_the_cutoff(
    day: str, files: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["recover", "--cutoff", day, *files]) == 1

    assert f"the cutoff must be a training day, and day {day} is not" in capsys.readouterr().err


def test_missing_data_is_one_clear_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["recover", "--cutoff", "62", "--raw", str(tmp_path)]) == 1

    assert capsys.readouterr().err.startswith("Stopped: Refused to open")
