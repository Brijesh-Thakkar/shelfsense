"""Gate G1 passes only when every single check passes. Run on synthetic files."""

import shutil
from pathlib import Path

import pytest
import yaml
from shelfsense_pipeline.gates.__main__ import main
from shelfsense_pipeline.profile.__main__ import main as profile_main
from shelfsense_pipeline.synthetic.generate import Dataset

ROOT = Path(__file__).parents[2]
G1 = "shelfsense_pipeline.gates.g1"
FLAG_CHECK = "shelfsense_pipeline.profile.measure.flag_means_out_of_stock"
DATA_REQUIREMENTS = [f"DATA-{number}" for number in range(1, 8)]


@pytest.fixture
def options(
    tmp_path: Path,
    tiny: Dataset,
    tiny_folder: Path,
    tiny_manifest: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """A run on tiny files where all is well. The tests and Git have their own tests."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(f"{G1}.run_tests", lambda _: (True, "9 passed"))
    monkeypatch.setattr(f"{G1}.uncommitted", list)
    # Too few tiny rows for the flag check.
    monkeypatch.setattr(FLAG_CHECK, lambda *_: True)

    raw = tmp_path / "raw"
    shutil.copytree(tiny_folder, raw)
    profile = yaml.safe_load((ROOT / "config" / "profile.yaml").read_text(encoding="utf-8"))
    profile["published"] = {name: {"low": -1e12, "high": 1e12} for name in profile["published"]}
    profile["synthetic_size"] = "tiny"
    data = yaml.safe_load((ROOT / "config" / "data.yaml").read_text(encoding="utf-8"))
    names = {"cities": "city_id", "stores": "store_id", "products": "product_id"}
    data["validation"]["counts"] = {
        "series": tiny.train.select("store_id", "product_id").n_unique(),
        **{name: tiny.train[column].n_unique() for name, column in names.items()},
    }
    for name, content in {"profile": profile, "data": data}.items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")

    files = ["--manifest", str(tiny_manifest), "--raw", str(raw)]
    files += ["--tiers", str(tmp_path / "tiers.yaml")]
    settings, page = str(tmp_path / "profile.yaml"), str(tmp_path / "profile.md")
    assert profile_main(["tiers", *files]) == 0
    assert profile_main(["profile", *files, "--config", settings, "--out", page]) == 0
    configs = ["--data-config", str(tmp_path / "data.yaml"), "--profile-config", settings]
    return [*files, *configs, "--profile-page", page, "--out", str(tmp_path / "gates" / "G1.md")]


def summary(tmp_path: Path) -> dict[str, str]:
    """The result of each requirement in the report."""
    page = (tmp_path / "gates" / "G1.md").read_text(encoding="utf-8")
    table = page.partition("## Every check")[0]
    cells = [line.strip("| ").split(" | ") for line in table.splitlines() if line.startswith("| ")]
    return {name: result for name, result, *_ in cells[2:]}


def test_the_gate_passes_and_reports_every_requirement(options: list[str], tmp_path: Path) -> None:
    assert main(["g1", *options]) == 0

    assert summary(tmp_path) == dict.fromkeys([*DATA_REQUIREMENTS, "Commit"], "pass")
    page = (tmp_path / "gates" / "G1.md").read_text(encoding="utf-8")
    assert "Result: **pass**" in page
    assert "`c374e85975c82816c495acfa904cc55ab14a47d3`" in page
    assert "| Missing values | cells that are null, NaN or infinite |" in page


def failing(options: list[str], tmp_path: Path) -> set[str]:
    assert main(["g1", *options]) == 1
    assert "Result: **FAIL**" in (tmp_path / "gates" / "G1.md").read_text(encoding="utf-8")
    return {name for name, result in summary(tmp_path).items() if result == "FAIL"}


def test_a_changed_test_week_fails_the_file_checks(options: list[str], tmp_path: Path) -> None:
    with (tmp_path / "raw" / "eval.parquet").open("ab") as file:
        file.write(b"x")

    assert failing(options, tmp_path) == {"DATA-1", "DATA-2"}


def test_missing_training_data_fails_everything_that_needs_it(
    options: list[str], tmp_path: Path
) -> None:
    (tmp_path / "raw" / "train.parquet").unlink()

    assert failing(options, tmp_path) == {f"DATA-{number}" for number in range(1, 6)}


def test_a_broken_rule_fails(options: list[str], tmp_path: Path) -> None:
    path = tmp_path / "data.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["validation"]["counts"]["stores"] += 1
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    assert failing(options, tmp_path) == {"DATA-2"}


def test_a_flag_that_points_the_other_way_fails(
    options: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FLAG_CHECK, lambda *_: False)

    # The profile page also shows the flag check, so it no longer matches.
    assert failing(options, tmp_path) == {"DATA-3", "DATA-5"}


@pytest.mark.parametrize(
    ("fact", "expected"),
    [("missing_values", {"DATA-5"}), ("hour_before_with_a_sale", {"DATA-4", "DATA-5"})],
)
def test_a_wrong_fact_fails(
    options: list[str], tmp_path: Path, fact: str, expected: set[str]
) -> None:
    path = tmp_path / "profile.yaml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["published"][fact] = {"value": 555, "decimals": 0}
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")

    assert failing(options, tmp_path) == expected


def test_an_outdated_profile_page_fails(options: list[str], tmp_path: Path) -> None:
    with (tmp_path / "profile.md").open("a", encoding="utf-8") as file:
        file.write("edited by hand\n")

    assert failing(options, tmp_path) == {"DATA-5"}


@pytest.mark.parametrize(
    ("tests", "requirement"),
    [
        ("pipeline/tests/test_schema.py", "DATA-3"),
        ("tests/test_leakage.py", "DATA-6"),
        ("tests/test_raw_data.py", "DATA-7"),
    ],
)
def test_a_failed_test_fails_its_requirement(
    options: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tests: str,
    requirement: str,
) -> None:
    assert (ROOT / tests).is_file()
    monkeypatch.setattr(f"{G1}.run_tests", lambda paths: (tests not in paths, "a result"))

    assert failing(options, tmp_path) == {requirement}


def test_uncommitted_work_fails(
    options: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"{G1}.uncommitted", lambda: ["config/data.yaml"])

    assert failing(options, tmp_path) == {"Commit"}


def test_a_bad_manifest_is_one_clear_line(
    options: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")

    assert main(["g1", *options, "--manifest", str(bad)]) == 1

    assert capsys.readouterr().err.startswith("Stopped: manifest: missing fields")
