"""The commands behind `make data` and `make validate-data`."""

from pathlib import Path

import pytest
import yaml
from shelfsense_pipeline.dataset.__main__ import main
from shelfsense_pipeline.dataset.validate import Report, Skipped
from shelfsense_pipeline.synthetic.generate import Dataset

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


def test_validation_passes_when_the_files_match_the_settings(
    tmp_path: Path,
    tiny: Dataset,
    tiny_folder: Path,
    tiny_manifest: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    series = tiny.train.select("city_id", "store_id", "product_id").unique()
    counts = {
        "series": series.height,
        "cities": series["city_id"].n_unique(),
        "stores": series["store_id"].n_unique(),
        "products": series["product_id"].n_unique(),
    }
    settings = yaml.safe_load(Path(CONFIG).read_text(encoding="utf-8"))
    settings["validation"]["counts"] = counts
    config = tmp_path / "data.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    options = ["--manifest", str(tiny_manifest), "--raw", str(tiny_folder)]

    assert main(["validate", *options, "--config", str(config)]) == 0

    shown = capsys.readouterr().out
    zero_discounts = tiny.train.filter(discount=0).height
    assert zero_discounts > 0
    assert f"known oddity: discount equal to 0: {zero_discounts} (for example: store_id" in shown
    assert "train: valid, SHA-256 matches, 0 rules skipped" in shown
    assert "eval: valid" in shown


def test_validation_fails_and_still_reports_every_file(
    tiny_folder: Path, tiny_manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = ["--manifest", str(tiny_manifest), "--raw", str(tiny_folder), "--config", CONFIG]

    assert main(["validate", *options]) == 1

    shown = capsys.readouterr().out
    assert "train: BROKEN" in shown
    assert "eval: BROKEN" in shown
    assert shown.count("error: number of stores is 4, expected 898: 894") == 2


def test_a_run_with_only_skipped_rules_fails_and_names_them(
    tiny_folder: Path,
    tiny_manifest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = Report(errors=[], oddities=[], skipped=[Skipped("some rule", "some reason")])
    monkeypatch.setattr("shelfsense_pipeline.dataset.__main__.validate", lambda *_: report)
    options = ["--manifest", str(tiny_manifest), "--raw", str(tiny_folder), "--config", CONFIG]

    assert main(["validate", *options]) == 1

    shown = capsys.readouterr().out
    assert "train: INCOMPLETE, SHA-256 matches, 1 rules skipped" in shown
    assert shown.count("skipped: some rule: some reason") == 2
