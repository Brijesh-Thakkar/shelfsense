"""The commands behind `make fit-judge` and `make judge-recovery`."""

import re
from pathlib import Path

import pytest
import yaml
from shelfsense_pipeline.judge.__main__ import main
from shelfsense_pipeline.recovery.settings import RecoverySettings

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


@pytest.fixture
def judged(
    files: list[str], quick: RecoverySettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """The arguments of a run that touches nothing in the repo. Its models are tiny."""
    monkeypatch.setattr(
        "shelfsense_pipeline.judge.__main__.load_recovery_settings", lambda _: quick
    )
    monkeypatch.setattr("shelfsense_pipeline.judge.__main__.uncommitted", list)
    paths = {"--log": "log.md", "--out": "out.md", "--work": "work"}
    for name, file in paths.items():
        files += [name, str(tmp_path / file)]
    return files


def test_the_tuning_days_need_no_confirmation(
    judged: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["recovery", "--days", "tuning", *judged]) == 0

    page = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert "scores on the tuning days" in page
    assert "Days 43 to 62" in capsys.readouterr().out
    assert not (tmp_path / "log.md").exists()
    assert list((tmp_path / "work").iterdir()) == []


def test_the_choices_page_shows_every_option(judged: list[str], tmp_path: Path) -> None:
    assert main(["choose", *judged]) == 0

    page = (tmp_path / "out.md").read_text(encoding="utf-8")
    lines = page.splitlines()
    assert sum(line.startswith("| R1 | none |") for line in lines) == 3
    assert sum(line.startswith("| R2 | one") for line in lines) == 6
    assert page.count("**picked**") == 2
    for part in ("Is expected demand biased?", "| all |", "Real variance", "Days 43 to 62"):
        assert part in page
    assert not (tmp_path / "log.md").exists()
    assert list((tmp_path / "work").iterdir()) == []


def test_the_choices_of_r3_have_their_own_page(judged: list[str], tmp_path: Path) -> None:
    assert main(["choose-r3", *judged]) == 0

    page = (tmp_path / "out.md").read_text(encoding="utf-8")
    options = [line for line in page.splitlines() if re.match(r"\| 1\.[258] \|", line)]
    assert len(options) == 9
    assert page.count("**picked**") == 1
    assert "| high demand |" in page
    assert "The judging days were not used" in page
    assert not (tmp_path / "log.md").exists()


@pytest.mark.parametrize("extra", [[], ["--confirm", "no"], ["--confirm", "yes"]])
def test_the_judging_days_are_refused_without_confirmation_and_reason(
    judged: list[str], tmp_path: Path, extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["recovery", "--days", "judging", *extra, *judged]) == 1

    assert "Stopped: " in (shown := capsys.readouterr().err)
    assert 'REASON="why"' in shown
    assert not (tmp_path / "log.md").exists()
    assert not (tmp_path / "out.md").exists()


def test_every_judging_run_is_logged(judged: list[str], tmp_path: Path) -> None:
    """On synthetic data, so this says nothing about the real judging days."""
    for reason in ("first | look", "second\nlook"):
        run = ["recovery", "--days", "judging", "--confirm", "yes", "--reason", reason]
        assert main([*run, *judged]) == 0

    lines = (tmp_path / "log.md").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# Every look at the judging days"
    assert re.fullmatch(r"\| \d{4}-\d\d-\d\d \| `[0-9a-f]{40}` \| first / look \|", lines[-2])
    assert lines[-1].endswith("| second look |")
    assert "scores on the judging days" in (tmp_path / "out.md").read_text(encoding="utf-8")


def test_uncommitted_work_is_refused(
    judged: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("shelfsense_pipeline.judge.__main__.uncommitted", lambda: ["config/x"])

    for command in ("recovery", "choose", "choose-r3"):
        assert main([command, *judged]) == 1
        assert "commit first" in capsys.readouterr().err
