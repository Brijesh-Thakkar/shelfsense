"""`make forecast-tuning`, and what keeps the judging days and the test week closed."""

import re
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import polars as pl
import pytest
from shelfsense_pipeline.forecast import __main__ as command
from shelfsense_pipeline.forecast.__main__ import main
from shelfsense_pipeline.forecast.quantiles import POINT, column
from shelfsense_pipeline.forecast.settings import (
    Chosen,
    ForecastSettings,
    load_forecast_settings,
)
from shelfsense_pipeline.forecast.truth import (
    FULL,
    PRICE_OFF,
    RECORDED_ZERO,
    price_status,
    with_truth,
)
from shelfsense_pipeline.recovery.settings import RecoverySettings

ROOT = Path(__file__).parents[2]
REAL = load_forecast_settings(ROOT / "config" / "forecast.yaml")
LOG = "log.md"


def use(monkeypatch: pytest.MonkeyPatch, settings: ForecastSettings) -> None:
    monkeypatch.setattr(command, "load_forecast_settings", lambda _: settings)


@pytest.fixture
def small() -> ForecastSettings:
    parameters = {**REAL.model.parameters, "min_data_in_leaf": 5}
    return replace(REAL, model=replace(REAL.model, rounds=3, parameters=parameters))


@pytest.fixture
def files(
    tiny_folder: Path,
    tiny_manifest: Path,
    small: ForecastSettings,
    quick: RecoverySettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """A run on synthetic data that touches nothing in the repo. The test week is not there."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(command, "load_recovery_settings", lambda _: quick)
    monkeypatch.setattr(command, "uncommitted", list)
    use(monkeypatch, small)
    raw = tmp_path / "raw"
    raw.mkdir()
    copyfile(tiny_folder / "train.parquet", raw / "train.parquet")
    paths = {"--raw": "raw", "--log": LOG, "--out": "out.md", "--work": "work"}
    found = ["--manifest", str(tiny_manifest)]
    for name, file in paths.items():
        found += [name, str(tmp_path / file)]
    return found


def test_the_tuning_days_give_a_full_report(
    files: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(files) == 0

    page = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert "# Forecasts: scores on the tuning days" in page
    assert "**Days 42 to 62.**" in page
    assert re.search(r"The WPE of M1 is \*\*[+-]", page)
    for model in ("B0", "B1", "B2", "M1"):
        assert f"| {model} |" in page
    for part in ("By days ahead", "By tier", "By price", "By cutoff", "when stock ran out"):
        assert part in page
    assert page.count("**picked**") == 1
    assert page.count("**used**") == 2
    assert "nan" not in page
    assert "Took " in capsys.readouterr().out
    # Only the tuning cutoffs were made, and nothing was logged.
    made = {path.stem.split("-")[-1] for path in (tmp_path / "work").rglob("*.parquet")}
    assert made == {"41", "48", "55"}
    assert not (tmp_path / LOG).exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([], "--confirm yes"),
        (["--confirm", "yes"], "needs a reason"),
        (["--confirm", "yes", "--reason", "  "], "needs a reason"),
        (["--confirm", "yes", "--reason", "gate"], "nothing is frozen yet"),
    ],
)
def test_the_judging_days_are_refused(
    files: list[str],
    small: ForecastSettings,
    tmp_path: Path,
    extra: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use(monkeypatch, replace(small, chosen=None))

    assert main(["--days", "judging", *extra, *files]) == 1

    assert message in capsys.readouterr().err
    assert not (tmp_path / LOG).exists()
    assert not (tmp_path / "work").exists()


def test_a_judging_run_is_logged_and_chooses_nothing(
    files: list[str], small: ForecastSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On synthetic data, so this says nothing about the real judging days."""
    use(monkeypatch, replace(small, chosen=Chosen("small", {"b2": "mean", "m1": "median"})))

    run = ["--days", "judging", "--confirm", "yes", "--reason", "a test"]
    assert main([*run, *files]) == 0

    assert "| Forecast: a test |" in (tmp_path / LOG).read_text(encoding="utf-8")
    page = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert "**Days 63 to 90.**" in page
    assert "**picked**" not in page
    assert not list((tmp_path / "work").rglob("*large*"))


def test_work_that_is_not_committed_is_refused(
    files: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(command, "uncommitted", lambda: ["pipeline/new.py"])

    assert main(files) == 1
    assert "commit first" in capsys.readouterr().err


def test_no_forecast_code_opens_the_test_week() -> None:
    for file in Path(command.__file__).parent.glob("*.py"):
        text = file.read_text(encoding="utf-8")
        assert not re.search(r"""["']eval["']|eval\.parquet""", text), file.name


def test_the_price_status_of_a_day() -> None:
    days = pl.DataFrame({"discount": [1.0, 1.2, 0.8, 0.0]})

    assert days.select(price_status()).to_series().to_list() == [
        FULL,
        FULL,
        PRICE_OFF,
        RECORDED_ZERO,
    ]


def test_a_missing_or_extra_forecast_is_an_error() -> None:
    day = pl.date(2024, 5, 8)
    truth = pl.select(store_id=1, product_id=1, dt=day, truth=1.0)
    forecast = pl.select(store_id=1, product_id=1, as_of=pl.date(2024, 5, 7), horizon=1, q50=2.0)
    point = pl.col(column(0.5))

    assert with_truth(forecast, truth, point)[POINT].to_list() == [2.0]
    other_day = truth.with_columns(dt=pl.date(2024, 5, 9))
    for wrong in (other_day, truth.clear()):
        with pytest.raises(ValueError, match="a forecast is missing"):
            with_truth(forecast, wrong, point)
