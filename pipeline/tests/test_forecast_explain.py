"""The proof on synthetic data: the perfect forecast is perfect, and the verdict follows a rule."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from shelfsense_pipeline.forecast import explain, explain_world
from shelfsense_pipeline.forecast.explain_report import render
from shelfsense_pipeline.forecast.explain_world import (
    IN_STOCK,
    PERFECT,
    TRUE_DEMAND,
    WAYS,
    WEIGHTED,
    ExplainSettings,
    Score,
    World,
    failures,
    make_world,
)
from shelfsense_pipeline.forecast.quantiles import MEAN, MEDIAN
from shelfsense_pipeline.forecast.run import MODELS
from shelfsense_pipeline.forecast.settings import load_forecast_settings
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.synthetic.config import SyntheticConfig

ROOT = Path(__file__).parents[2]
FORECAST = load_forecast_settings(ROOT / "config" / "forecast.yaml")
SETTINGS = ExplainSettings(**yaml.safe_load((ROOT / "config" / "explain.yaml").read_text()))


@pytest.fixture
def world(
    tiny_config: SyntheticConfig,
    quick: RecoverySettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> World:
    """Real steps on four fake stores and two cutoffs, with tiny models."""
    monkeypatch.chdir(ROOT)
    small = replace(
        FORECAST,
        model=replace(FORECAST.model, rounds=2),
        cutoffs={"tuning": [41], "judging": [62]},
    )
    monkeypatch.setattr(explain_world, "load_forecast_settings", lambda _: small)
    monkeypatch.setattr(explain_world, "load_recovery_settings", lambda _: quick)
    return make_world(11, 0, replace(SETTINGS, draws=200, threads=1), tmp_path, tiny_config)


def test_the_perfect_forecast_is_perfect_only_against_true_demand(world: World) -> None:
    perfect = {way: world.scores[way][PERFECT] for way in WAYS}

    assert abs(perfect[TRUE_DEMAND].wpe[MEAN]) < 0.1
    assert perfect[IN_STOCK].wpe[MEAN] > perfect[TRUE_DEMAND].wpe[MEAN] + 0.05
    assert abs(perfect[WEIGHTED].wpe[MEAN]) < perfect[IN_STOCK].wpe[MEAN]
    # No other forecast can beat it on the truth.
    assert world.order(TRUE_DEMAND, [PERFECT, *MODELS])[0] == PERFECT
    assert 0.2 < world.in_stock < 0.7
    assert world.average_weight == pytest.approx(1, abs=0.15)


def world_of(losses: Mapping[str, Mapping[str, float]], bias: float, follows: float = 0) -> World:
    def score(way: str, model: str) -> Score:
        return Score(losses[way].get(model, 1), 0.8, {MEAN: bias, MEDIAN: bias - 0.1})

    scores = {way: {model: score(way, model) for model in (PERFECT, *MODELS)} for way in WAYS}
    return World(1, follows, 0.4, 0.99, scores)


GOOD = {"b1": 3.0, "b2": 2.0, "m1": 1.5}
SWAPPED = {"b1": 3.0, "b2": 1.4, "m1": 1.5}


@pytest.mark.parametrize(
    ("weighted", "bias", "problems"),
    [(GOOD, 0.05, 0), (GOOD, -0.051, 1), (SWAPPED, 0.0, 1), (SWAPPED, 0.2, 2)],
)
def test_each_part_of_the_rule_can_fail(
    weighted: Mapping[str, float], bias: float, problems: int
) -> None:
    # The plain in-stock order is wrong in every case, and must not matter.
    one = world_of({TRUE_DEMAND: GOOD, IN_STOCK: SWAPPED, WEIGHTED: weighted}, bias)

    assert len(failures(one, SETTINGS)) == problems
    text = render([one, replace(one, follows_busy_days=0.5)], SETTINGS)
    assert ("**Yes.**" in text) == (problems == 0)
    assert ("**NO.**" in text) == (problems > 0)


class Now:
    """Stands in for the pool of processes."""

    def __init__(self, *_: object, **__: object) -> None: ...
    def __enter__(self) -> Now:
        return self

    def __exit__(self, *_: object) -> None: ...
    def submit(self, _: object, seed: int, follows: float, *__: object) -> Now:
        self.world = (seed, follows)
        waiting = Now()
        waiting.world = self.world
        return waiting

    def result(self) -> World:
        seed, follows = self.world
        # The harder world always fails, and seed 12 may.
        bad = follows > 0 or (seed == 12 and BAD)
        ways = {TRUE_DEMAND: GOOD, IN_STOCK: SWAPPED, WEIGHTED: SWAPPED if bad else GOOD}
        return replace(world_of(ways, 0, follows), seed=seed)


BAD = False


@pytest.mark.parametrize("bad", [False, True])
def test_only_a_normal_world_can_stop_the_work(
    bad: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(explain, "ProcessPoolExecutor", Now)
    monkeypatch.setitem(globals(), "BAD", bad)
    out = tmp_path / "out.md"

    assert explain.main(["--out", str(out)]) == int(bad)

    assert "Everything here is synthetic" in out.read_text(encoding="utf-8")
    assert ("STOP: the weights are not good enough. seed 12" in capsys.readouterr().err) == bad
