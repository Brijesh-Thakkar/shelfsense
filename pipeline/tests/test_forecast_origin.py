"""The fingerprint follows every module that can change a forecast, and nothing else."""

import pytest
from shelfsense_pipeline.forecast import origin
from shelfsense_pipeline.forecast.origin import code_of, modules_of

RUN = "shelfsense_pipeline.forecast.run"


def test_everything_that_makes_a_forecast_is_in_the_fingerprint() -> None:
    found = {name.removeprefix("shelfsense_pipeline.") for name in modules_of(RUN)}

    assert {
        *("forecast.run", "forecast.model", "forecast.baselines", "forecast.similar_days"),
        *("forecast.quantiles", "forecast.data", "forecast.settings"),
        *("features.families", "features.requests", "features.clean"),
        *("recovery.gamma_poisson", "recovery.expected", "recovery.draws", "profile.tiers"),
    } <= found
    # These only read forecasts, so a change to them must not throw any away.
    assert not {"forecast.report", "forecast.metrics", "forecast.weights"} & found


def test_a_change_deep_inside_changes_the_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    before = code_of(RUN)
    assert code_of(RUN) == before

    changed = {**modules_of(RUN), "shelfsense_pipeline.recovery.draws": "# another way"}
    monkeypatch.setattr(origin, "modules_of", lambda _: changed)
    assert code_of(RUN) != before


def test_other_libraries_change_the_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    before = code_of(RUN)

    monkeypatch.setattr(origin, "version", lambda _: "0")

    assert code_of(RUN) != before


def test_a_module_that_does_not_exist_is_an_error() -> None:
    with pytest.raises(ValueError, match="there is no module"):
        code_of("shelfsense_pipeline.nothing")
