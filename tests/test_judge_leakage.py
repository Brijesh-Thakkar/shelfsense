"""TEST-2 for the judge: a judged day never depends on days after its cutoff.

The subject is everything that the judge gets back by `as_of`: the runs with a cutoff up to then.
"""

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from leakage_kit import DELETED, SCRAMBLED, Tables, find_leaks
from shelfsense_pipeline.judge.copies import PROTOCOLS, REALISTIC, Task
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.judge.weekly import recover_weekly
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.generate import generate

CONFIG = Path(__file__).parents[1] / "config"
RECOVERY = load_recovery_settings(CONFIG / "recovery.yaml")
JUDGE = load_judge_settings(CONFIG / "judge.yaml")
DAY_ONE, FIRST = date(2024, 3, 28), date(2024, 5, 9)
# Days 49, 56 and 62.
CUTOFFS = [date(2024, 5, 15), date(2024, 5, 22), date(2024, 5, 28)]
SEED = 11


@pytest.fixture(scope="module")
def rows() -> pl.DataFrame:
    config = load_config(CONFIG / "synthetic.yaml", "tiny")
    return generate(config, np.random.default_rng(config.seed)).train


def make_task(rows: pl.DataFrame, folder: Path, last: date) -> Task:
    return Task(rows.lazy(), DAY_ONE, FIRST, last, folder, JUDGE)


def known_by(requests: pl.DataFrame) -> list[date]:
    return [cutoff for cutoff in CUTOFFS if cutoff <= requests["as_of"][0]]


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_weekly_runs_do_not_depend_on_later_days(
    rows: pl.DataFrame, protocol: str, tmp_path: Path
) -> None:
    """The hidden copy reaches the end of the data, and its later days are changed."""
    hidden = PROTOCOLS[protocol](make_task(rows, tmp_path, date(2024, 6, 25))).rows.collect()

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        return recover_weekly(tables.history.lazy(), known_by(requests), "r1", RECOVERY)

    assert find_leaks(subject, hidden, CUTOFFS, seed=SEED) == []


def test_realistic_hiding_does_not_depend_on_later_days(rows: pl.DataFrame, tmp_path: Path) -> None:
    """Here the true rows are changed, so the pretend stock is covered as well."""

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        copy = PROTOCOLS[REALISTIC](make_task(tables.history, tmp_path, CUTOFFS[-1]))
        truth = copy.truth.filter(pl.col("dt") <= requests["as_of"][0])
        found = recover_weekly(copy.rows, known_by(requests), "r1", RECOVERY)
        return truth.join(found, on=["store_id", "product_id", "dt"], maintain_order="left")

    assert find_leaks(subject, rows, CUTOFFS[:2], seed=SEED) == []


def test_one_run_for_all_weeks_is_caught(rows: pl.DataFrame, tmp_path: Path) -> None:
    """Deliberately leaky, and it exists only here: every day comes from the last run."""
    hidden = PROTOCOLS[REALISTIC](make_task(rows, tmp_path, date(2024, 6, 25))).rows.collect()

    def subject(tables: Tables, requests: pl.DataFrame) -> pl.DataFrame:
        last = min(CUTOFFS[-1], date.fromisoformat(str(tables.history["dt"].max())))
        # Scrambled flags are large numbers. Make them 0 or 1, so that they can be read.
        flags = pl.col("hours_stock_status").list.eval(pl.element() % 2)
        found = recover_weekly(tables.history.lazy().with_columns(flags), [last], "r1", RECOVERY)
        return found.filter(pl.col("dt") <= requests["as_of"][0])

    leaks = find_leaks(subject, hidden, CUTOFFS[:1], seed=SEED)

    assert {SCRAMBLED, DELETED} <= {leak.check for leak in leaks}
    assert all("recovered" in leak.columns for leak in leaks)
