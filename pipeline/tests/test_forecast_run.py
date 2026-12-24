"""One run over some cutoffs: finished pieces are kept, and M1 and B2 get the right demand."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.forecast import run as module
from shelfsense_pipeline.forecast.data import cut
from shelfsense_pipeline.forecast.pieces import Pieces
from shelfsense_pipeline.forecast.run import B2, M1, Run, Settings, forecast_learned
from shelfsense_pipeline.forecast.settings import load_forecast_settings
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.synthetic.generate import Dataset

FORECAST = load_forecast_settings(Path(__file__).parents[2] / "config" / "forecast.yaml")
FIRST_DAY, CUTOFF = date(2024, 3, 28), date(2024, 5, 7)
type RunMaker = Callable[[str], Run]


@pytest.fixture
def said() -> list[str]:
    return []


@pytest.fixture
def make(tiny: Dataset, quick: RecoverySettings, tmp_path: Path, said: list[str]) -> RunMaker:
    forecast = replace(FORECAST, model=replace(FORECAST.model, rounds=2))

    def start(commit: str) -> Run:
        settings = Settings(forecast, quick)
        pieces = Pieces.of(tmp_path, commit, settings)
        return Run(tiny.train.lazy(), FIRST_DAY, ["small"], settings, pieces, said.append)

    return start


def test_a_run_that_starts_again_makes_only_what_is_missing(
    make: RunMaker, said: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    crash = RuntimeError("the computer went off")

    def fail(*_: object) -> pl.DataFrame:
        raise crash

    with monkeypatch.context() as patch:
        patch.setattr(module, "recover_demand", fail)
        with pytest.raises(RuntimeError):
            make("one").make([41])
    assert [line.split()[-1] for line in said] == ["b0-41", "b1-41", "b2-small-41"]

    said.clear()
    make("one").make([41])
    assert [line.split()[-1] for line in said] == ["recovered-41", "m1-small-41"]

    said.clear()
    make("one").make([41])
    assert said == []


def test_other_code_never_uses_old_pieces(make: RunMaker, said: list[str]) -> None:
    make("one").make_baselines(41)
    said.clear()

    make("two").make_baselines(41)

    assert len(said) == 2


def test_a_piece_that_was_not_finished_does_not_count(tmp_path: Path) -> None:
    pieces = Pieces.of(tmp_path, "commit", "settings")
    (pieces.folder / "half.unfinished").write_bytes(b"half a file")

    assert not pieces.has("half")
    pieces.save("half", pl.DataFrame({"a": [1]}))
    assert pieces.has("half")
    assert pieces.load("half")["a"].to_list() == [1]
    assert Pieces.of(tmp_path, "commit", "other settings").folder != pieces.folder


def test_b2_never_gets_recovered_demand(tiny: Dataset, quick: RecoverySettings) -> None:
    known = cut(tiny.train.lazy(), tiny.train.lazy(), CUTOFF, 7)
    settings = Settings(FORECAST, quick)

    with pytest.raises(ValueError, match="B2 must not have it"):
        forecast_learned(known, B2, pl.DataFrame(), ["small"], settings)
    with pytest.raises(ValueError, match="M1 needs recovered demand"):
        forecast_learned(known, M1, None, ["small"], settings)


def test_only_what_makes_a_forecast_is_in_its_recipe(quick: RecoverySettings) -> None:
    recipe = Settings(FORECAST, quick).recipe

    scoring = replace(FORECAST, chosen=None, point_tolerance=1.0, cutoffs=FORECAST.cutoffs)
    assert Settings(scoring, quick).recipe == recipe
    fewer = replace(FORECAST, model=replace(FORECAST.model, rounds=7))
    assert Settings(fewer, quick).recipe != recipe
