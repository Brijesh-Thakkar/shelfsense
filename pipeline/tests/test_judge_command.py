"""The commands behind `make fit-judge` and `make judge-recovery`."""

from pathlib import Path

import pytest
import yaml
from shelfsense_pipeline.judge.__main__ import main

ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


@pytest.fixture
def files(tiny_folder: Path, tiny_manifest: Path) -> list[str]:
    return ["--manifest", str(tiny_manifest), "--raw", str(tiny_folder)]


def config_with(tmp_path: Path, largest_gap: float) -> list[str]:
    raw = yaml.safe_load((ROOT / "config" / "judge.yaml").read_text(encoding="utf-8"))
    raw["fit"] |= {"largest_gap": largest_gap, "step": 0.1}
    path = tmp_path / "judge.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return ["--config", str(path)]


def test_the_fit_shows_real_against_pretend_run_outs(
    files: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["fit", *files, *config_with(tmp_path, largest_gap=1)]) == 0

    shown = capsys.readouterr().out
    assert "| 21 | 100.0% | 100.0% | +0.0 |" in shown
    assert "Frozen: Factor(center=0.1, spread=0.44)" in shown


def test_a_gap_that_is_too_large_stops_the_work(
    files: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["fit", *files, *config_with(tmp_path, largest_gap=0)]) == 1

    assert "Stopped: a gap is over 0 points" in capsys.readouterr().err
