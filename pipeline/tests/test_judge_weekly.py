"""An oracle scores exactly 0, and a cheat finds nothing to read."""

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.judge.copies import PROTOCOLS, Copy, Task
from shelfsense_pipeline.judge.metrics import WAPE, WPE, measure
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.judge.weekly import recover_weekly, score_days
from shelfsense_pipeline.recovery.history import TOTAL_SALES
from shelfsense_pipeline.recovery.method import Estimate, Evidence
from shelfsense_pipeline.recovery.recover import METHODS
from shelfsense_pipeline.recovery.settings import RecoverySettings, load_recovery_settings
from shelfsense_pipeline.synthetic.generate import Dataset

CONFIG = Path(__file__).parents[2] / "config"
SETTINGS = load_recovery_settings(CONFIG / "recovery.yaml")
DAY_ONE, FIRST, LAST = date(2024, 3, 28), date(2024, 5, 9), date(2024, 5, 28)
CUTOFFS = [date(2024, 5, 15), date(2024, 5, 22), LAST]


@pytest.fixture(scope="module", params=PROTOCOLS)
def copy(
    request: pytest.FixtureRequest, tiny: Dataset, tmp_path_factory: pytest.TempPathFactory
) -> Copy:
    folder = tmp_path_factory.mktemp("weekly")
    settings = load_judge_settings(CONFIG / "judge.yaml")
    return PROTOCOLS[request.param](Task(tiny.train.lazy(), DAY_ONE, FIRST, LAST, folder, settings))


def cheat(evidence: Evidence, _: RecoverySettings) -> Estimate:
    """Add up everything that a method can see, also the sales of hours that are flagged."""
    history = evidence.history
    in_flagged_hours = (history.sales * history.flagged).sum(axis=1)
    seen = np.maximum(evidence.observed_sales + in_flagged_hours, evidence.actual_sales)
    return Estimate(seen, pl.repeat("cheat", len(seen), eager=True))


@pytest.fixture
def test_methods(tiny: Dataset, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """They run through `recover()` like every real method, and exist only here."""

    def oracle(evidence: Evidence, _: RecoverySettings) -> Estimate:
        key = ["store_id", "product_id", "dt"]
        real = tiny.train.select(
            pl.col("store_id", "product_id").cast(pl.Int32),
            pl.col("dt").str.to_date(),
            real=TOTAL_SALES,
        )
        found = evidence.history.days.join(real, on=key, how="left", maintain_order="left")
        return Estimate(found["real"].to_numpy(), pl.repeat("oracle", found.height, eager=True))

    monkeypatch.setitem(METHODS, "oracle", oracle)
    monkeypatch.setitem(METHODS, "cheat", cheat)
    yield


@pytest.mark.usefixtures("test_methods")
def test_the_oracle_scores_exactly_0(copy: Copy) -> None:
    scored = score_days(copy.truth, recover_weekly(copy.rows, CUTOFFS, "oracle", SETTINGS))

    assert scored.height > 0
    assert measure(scored, WAPE) == 0
    assert measure(scored, WPE) == 0


@pytest.mark.usefixtures("test_methods")
def test_the_cheat_gets_no_further_than_raw_sales(copy: Copy, tiny: Dataset) -> None:
    def errors(rows: pl.LazyFrame, method: str) -> pl.Series:
        scored = score_days(copy.truth, recover_weekly(rows, CUTOFFS, method, SETTINGS))
        clean = scored.filter("never_flagged")
        return clean["recovered"] - clean["truth"]

    raw = errors(copy.rows, "r0")
    assert (raw < -0.05).any()
    assert errors(copy.rows, "cheat").to_list() == pytest.approx(raw.to_list(), abs=1e-6)

    # If the judge only marked the hidden hours and left their sales, the cheat would find them.
    key = ["store_id", "product_id", "dt"]
    only_marked = copy.rows.drop("sale_amount", "hours_sale").join(
        tiny.train.lazy().select(*key, "sale_amount", "hours_sale"), on=key
    )
    assert errors(only_marked, "cheat").to_list() == pytest.approx([0] * len(raw), abs=1e-6)


def test_each_day_comes_from_the_first_run_that_may_see_it(copy: Copy) -> None:
    weekly = recover_weekly(copy.rows, CUTOFFS, "r1", SETTINGS)

    assert not weekly.select("store_id", "product_id", "dt").is_duplicated().any()
    last_week = recover_weekly(copy.rows, CUTOFFS[-1:], "r1", SETTINGS).filter(
        pl.col("dt") > CUTOFFS[1]
    )
    assert weekly.filter(pl.col("dt") > CUTOFFS[1]).equals(last_week)


def test_a_missing_cutoff_is_an_error(copy: Copy) -> None:
    with pytest.raises(ValueError, match="a cutoff is missing"):
        score_days(copy.truth, recover_weekly(copy.rows, CUTOFFS[:1], "r0", SETTINGS))
