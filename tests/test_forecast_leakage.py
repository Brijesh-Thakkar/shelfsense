"""TEST-2 for the forecasts: none of them uses anything later than its cutoff, except the plan.

The subject is the whole forecast made on `as_of`: recovery, training, the errors of the baselines,
and all quantiles. So every step in between is covered too.
"""

from collections.abc import Mapping
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from leakage_kit import DELETED, SCRAMBLED, Tables, find_leaks
from shelfsense_pipeline.forecast.data import Known, cut, forecast_panel
from shelfsense_pipeline.forecast.model import ask_week, make_lesson, recover_demand, train
from shelfsense_pipeline.forecast.quantiles import POINT, column
from shelfsense_pipeline.forecast.run import (
    B0,
    B1,
    BASELINES,
    LEARNED,
    M1,
    Settings,
    forecast_baselines,
    forecast_learned,
)
from shelfsense_pipeline.forecast.settings import load_forecast_settings
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.generate import generate

CONFIG = Path(__file__).parents[1] / "config"
FIRST_DAY = date(2024, 3, 28)
# The first tuning cutoff, and as late as the kit can go.
AS_OF_DATES = [FIRST_DAY + timedelta(days=days) for days in (40, 81)]
SEED = 13
# The `tiny` data has few series. With the real settings the models could hardly learn from it, and
# a model that is nearly constant cannot show a leak. So the leaves are small, and learn fast.
FAST = {"min_data_in_leaf": 5, "num_leaves": 15, "learning_rate": 0.3}
RECOVERY = load_recovery_settings(CONFIG / "recovery.yaml")
FORECAST = load_forecast_settings(CONFIG / "forecast.yaml")
EXPECTED = RECOVERY.r2.expected
SETTINGS = Settings(
    replace(
        FORECAST,
        model=replace(
            FORECAST.model,
            rounds=8,
            options={"fast": FAST},
            parameters={**FORECAST.model.parameters, "num_threads": 1},
        ),
    ),
    replace(
        RECOVERY,
        r2=replace(
            RECOVERY.r2,
            expected=replace(
                EXPECTED, rounds=8, parameters={**EXPECTED.parameters, **FAST, "num_threads": 1}
            ),
        ),
    ),
)
QUANTILES = {column(level) for level in FORECAST.quantiles}


@pytest.fixture(scope="module")
def rows() -> pl.DataFrame:
    config = load_config(CONFIG / "synthetic.yaml", "tiny")
    return generate(config, np.random.default_rng(config.seed)).train


def known_on(tables: Tables, as_of: date) -> Known:
    return cut(tables.history.lazy(), tables.plan.lazy(), as_of, 7)


def baselines(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
    """Both side by side, in the order of the requests."""
    known = known_on(tables, requests["as_of"][0])
    found: Mapping[str, pl.DataFrame] = dict(forecast_baselines(known, FIRST_DAY, SETTINGS))
    values = [
        found[name].select(pl.col(POINT, *QUANTILES).name.prefix(f"{name}_")) for name in BASELINES
    ]
    return pl.concat([found[B0].select("horizon"), *values], how="horizontal")


def learned(known: Known, model: str, recovered: pl.DataFrame | None) -> pl.DataFrame:
    return dict(forecast_learned(known, model, recovered, ["fast"], SETTINGS))["fast"]


def forecast(tables: Tables, requests: pl.DataFrame, model: str) -> pl.DataFrame:
    known = known_on(tables, requests["as_of"][0])
    return learned(known, model, recover_demand(known, SETTINGS.recovery) if model == M1 else None)


def readable(tables: Tables) -> Tables:
    """Scrambled flags are large numbers. Make them 0 or 1, so that a leaky run can read them."""
    flags = pl.col("hours_stock_status").list.eval(pl.element() % 2)
    return replace(tables, history=tables.history.with_columns(flags))


def last_day(tables: Tables) -> date:
    return date.fromisoformat(str(tables.history["dt"].max()))


@pytest.mark.parametrize("as_of", AS_OF_DATES)
def test_the_baselines_do_not_use_later_days(rows: pl.DataFrame, as_of: date) -> None:
    """Their error quantiles are part of the output. B1 may follow the planned price."""
    plan = {f"{B1}_{name}" for name in (POINT, *QUANTILES)}

    assert find_leaks(baselines, rows, [as_of], plan_outputs=plan, seed=SEED) == []


@pytest.mark.parametrize("as_of", AS_OF_DATES)
@pytest.mark.parametrize("model", LEARNED)
def test_m1_and_b2_do_not_use_later_days(rows: pl.DataFrame, model: str, as_of: date) -> None:
    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        return forecast(tables, requests, model)

    assert find_leaks(subject, rows, [as_of], plan_outputs=QUANTILES, seed=SEED) == []


def test_a_model_trained_on_later_days_is_caught(rows: pl.DataFrame) -> None:
    """Deliberately leaky, and it exists only here: B2 is trained once, on all days."""
    option, features = "fast", SETTINGS.recovery.features

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        everything = forecast_panel(known_on(readable(tables), last_day(tables)))
        lesson = make_lesson(everything, None, SETTINGS.forecast.model, features)
        as_of = requests["as_of"][0]
        honest = forecast_panel(known_on(tables, as_of))
        asked, values = ask_week(honest, "sale_amount", as_of, 7, features)
        model = train(lesson, 0.5, option, SETTINGS.forecast.model)
        return asked.with_columns(q50=pl.Series(np.asarray(model.predict(values))))

    leaks = find_leaks(subject, rows, AS_OF_DATES[:1], plan_outputs={"q50"}, seed=SEED)

    caught = {leak.check for leak in leaks}
    print(f"B2 trained on later days was caught by: {', '.join(sorted(caught))}")
    assert {SCRAMBLED, DELETED} <= caught


def test_recovery_run_once_for_all_cutoffs_is_caught(rows: pl.DataFrame) -> None:
    """Deliberately leaky, and it exists only here: M1 learns from an R2 that saw every day."""

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        as_of = requests["as_of"][0]
        everything = known_on(readable(tables), last_day(tables))
        recovered = recover_demand(everything, SETTINGS.recovery)
        return learned(known_on(tables, as_of), M1, recovered.filter(pl.col("dt") <= as_of))

    leaks = find_leaks(subject, rows, AS_OF_DATES[:1], plan_outputs=QUANTILES, seed=SEED)

    caught = {leak.check: leak.columns for leak in leaks}
    print(f"M1 on a leaky R2 was caught by: {', '.join(sorted(caught))}")
    assert {SCRAMBLED, DELETED} <= set(caught)
    assert "q50" in caught[SCRAMBLED]
