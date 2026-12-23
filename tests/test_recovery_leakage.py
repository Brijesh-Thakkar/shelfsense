"""TEST-2 and REC-2: recovery cannot use days after its cutoff, and the kit catches code that does.

The subject is the recovered table for every day up to `as_of`, with the cutoff on `as_of`.
"""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from leakage_kit import (
    DELETED,
    PLAN_AFTER_TARGET,
    PLAN_ON_TARGET,
    SCRAMBLED,
    Tables,
    find_leaks,
)
from shelfsense_pipeline.recovery.exposure import measure_exposure
from shelfsense_pipeline.recovery.groups import make_groups
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.method import Evidence, to_table
from shelfsense_pipeline.recovery.pattern import learn_pattern
from shelfsense_pipeline.recovery.recover import METHODS, recover
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.generate import generate

CONFIG = Path(__file__).parents[1] / "config"
SETTINGS = load_recovery_settings(CONFIG / "recovery.yaml")
FIRST_DAY = date(2024, 3, 28)
# Near the start, in the middle, and as late as the kit can go.
AS_OF_DATES = [FIRST_DAY + timedelta(days=days) for days in (6, 45, 81)]
SEED = 7
# The `tiny` data has few series. With the real settings the models of R2 and R3 could hardly
# learn from it, and a model that is nearly constant cannot show a leak.
# So its leaves are small here. A few rounds are enough to react to any changed value.
MODEL = SETTINGS.r2.expected
PARAMETERS = {**MODEL.parameters, "min_data_in_leaf": 5, "num_leaves": 15, "learning_rate": 0.3}
HOURLY = {**SETTINGS.r3.parameters, "min_data_in_leaf": 5, "num_leaves": 15, "learning_rate": 0.3}
SENSITIVE = replace(
    SETTINGS,
    r2=replace(SETTINGS.r2, expected=replace(MODEL, rounds=20, parameters=PARAMETERS)),
    r3=replace(SETTINGS.r3, rounds=20, parameters=HOURLY),
)


@pytest.fixture(scope="module")
def rows() -> pl.DataFrame:
    config = load_config(CONFIG / "synthetic.yaml", "tiny")
    return generate(config, np.random.default_rng(config.seed)).train


@pytest.mark.parametrize("as_of", AS_OF_DATES)
@pytest.mark.parametrize("method", METHODS)
def test_recovery_does_not_depend_on_later_days(
    rows: pl.DataFrame, method: str, as_of: date
) -> None:
    """Every column is compared, so the range and the random draws of R2 are covered too."""

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        return recover(tables.history.lazy(), requests["as_of"][0], method, SENSITIVE)

    assert find_leaks(subject, rows, [as_of], seed=SEED) == []


@pytest.mark.parametrize(
    ("method", "moved"),
    [("r2", {"recovered", "lower", "upper", "draws"}), ("r3", {"recovered"})],
)
def test_a_model_run_on_all_days_is_caught(
    rows: pl.DataFrame, method: str, moved: set[str]
) -> None:
    """Deliberately leaky, and it exists only here: the method runs once, on all days."""
    as_of = AS_OF_DATES[1]

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        last_day = date.fromisoformat(str(tables.history["dt"].max()))
        # Scrambled flags are large numbers. Make them 0 or 1, so that they can be read.
        flags = pl.col("hours_stock_status").list.eval(pl.element() % 2)
        everything = tables.history.lazy().with_columns(flags)
        found = recover(everything, last_day, method, SENSITIVE)
        return found.filter(pl.col("dt") <= requests["as_of"][0])

    leaks = find_leaks(subject, rows, [as_of], seed=SEED)

    caught = {leak.check: leak.columns for leak in leaks}
    assert moved <= caught[SCRAMBLED]
    assert moved <= caught[DELETED]


def test_an_hourly_pattern_learned_from_all_days_is_caught(rows: pl.DataFrame) -> None:
    """Deliberately leaky, and it exists only here. Everything else is cut at `as_of`."""

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        last_day = date.fromisoformat(str(tables.history["dt"].max()))
        # Scrambled flags are large numbers. Make them 0 or 1, so that they can be read.
        flags = pl.col("hours_stock_status").list.eval(pl.element() % 2)
        everything = read_history(tables.history.lazy().with_columns(flags), last_day)
        known = read_history(tables.history.lazy(), requests["as_of"][0])
        # The clusters come from the known days, so only the shares can leak.
        groups = make_groups(known, SETTINGS.store_clusters)
        all_groups = make_groups(everything, SETTINGS.store_clusters)
        leaky = learn_pattern(everything, all_groups, SETTINGS).by_group
        # Scrambled days can bring new categories. Keep the lines of the categories in `groups`.
        lines = leaky.reshape(len(all_groups.categories), -1)
        lines = lines[np.isin(all_groups.categories, groups.categories)].reshape(-1, 24)
        exposure = SETTINGS.exposure_of("r1")
        found = measure_exposure(known, lines, groups.of_day, exposure, SETTINGS)
        evidence = Evidence(known, lines, groups.of_day, *found)
        return to_table(evidence, METHODS["r1"](evidence, SETTINGS))

    leaks = find_leaks(subject, rows, AS_OF_DATES, seed=SEED)

    checks = ", ".join(sorted({leak.check for leak in leaks}))
    columns = ", ".join(sorted({name for leak in leaks for name in leak.columns}))
    print(f"The leaky pattern was caught by: {checks}. Columns that moved: {columns}")
    # The plan checks see it too, because the pattern groups later days by working or non-working.
    caught_by = {SCRAMBLED, DELETED, PLAN_ON_TARGET, PLAN_AFTER_TARGET}
    assert {leak.check for leak in leaks} == caught_by
    assert {leak.as_of for leak in leaks} == set(AS_OF_DATES)
    assert all({"observed_share", "recovered"} <= leak.columns for leak in leaks)
