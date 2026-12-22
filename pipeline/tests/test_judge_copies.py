"""The three hidden copies: what is hidden, what stays, and that hidden days are ordinary rows."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.dataset.rules import error_rules
from shelfsense_pipeline.dataset.settings import load_settings
from shelfsense_pipeline.judge.copies import FULL_DAYS, PROTOCOLS, RANDOM, REALISTIC, Copy, Task
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.schema import SALES_SCHEMA
from shelfsense_pipeline.synthetic.generate import Dataset

CONFIG = Path(__file__).parents[2] / "config"
SETTINGS = load_judge_settings(CONFIG / "judge.yaml")
VALIDATION = load_settings(CONFIG / "data.yaml").validation
DAY_ONE, FIRST, LAST = date(2024, 3, 28), date(2024, 5, 9), date(2024, 5, 28)
KEY = ["store_id", "product_id", "dt"]


@pytest.fixture(scope="module")
def copies(tiny: Dataset, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Copy]:
    folder = tmp_path_factory.mktemp("copies")
    task = Task(tiny.train.lazy(), DAY_ONE, FIRST, LAST, folder, SETTINGS)
    return {name: protocol(task) for name, protocol in PROTOCOLS.items()}


@pytest.fixture(params=PROTOCOLS)
def copy(request: pytest.FixtureRequest, copies: dict[str, Copy]) -> Copy:
    return copies[request.param]


def test_a_copy_holds_every_row_up_to_the_last_day_and_passes_the_rules(
    copy: Copy, tiny: Dataset
) -> None:
    rows = copy.rows.collect()

    known = tiny.train.filter(pl.col("dt") <= LAST.isoformat())
    assert rows.schema == SALES_SCHEMA
    assert rows.select(KEY).sort(KEY).equals(known.select(KEY).sort(KEY))
    rules = error_rules(VALIDATION, VALIDATION.periods["train"].days())
    broken = rows.select(rule.sum().alias(name) for name, rule in rules.items())
    assert broken.row(0) == (0,) * len(rules)


def test_the_truth_is_the_real_sales_of_in_stock_days(copy: Copy, tiny: Dataset) -> None:
    real = tiny.train.with_columns(pl.col("dt").str.to_date()).filter(
        pl.col("dt").is_between(FIRST, LAST), pl.col("stock_hour6_22_cnt") == 0
    )
    both = copy.truth.cast({"store_id": pl.Int64, "product_id": pl.Int64}).join(real, on=KEY)

    assert both.height == copy.truth.height == real.height > 100
    assert both["truth"].equals(both["sale_amount"], check_names=False)
    all_day = both["hours_stock_status"].list.sum() == 0
    assert both["never_flagged"].equals(all_day, check_names=False)


def test_only_touched_days_lose_sales(copy: Copy) -> None:
    shown = copy.rows.with_columns(pl.col("dt").str.to_date()).collect()
    both = copy.truth.cast({"store_id": pl.Int64, "product_id": pl.Int64}).join(shown, on=KEY)

    assert (both["sale_amount"] <= both["truth"]).all()
    kept = both.filter(~pl.col("touched"))
    assert kept["sale_amount"].equals(kept["truth"], check_names=False)
    assert 0 < both["touched"].sum() < both.height
    assert (both.filter(pl.col("hidden_hours") > 0)["touched"]).all()


def test_whole_days_are_hidden_completely(copies: dict[str, Copy]) -> None:
    hidden = copies[FULL_DAYS].truth.filter("touched")

    assert hidden.height > 0
    assert (hidden.filter("never_flagged")["hidden_hours"] == 24).all()


def test_random_hours_are_hidden_before_the_scored_days_too(
    copies: dict[str, Copy], tiny: Dataset
) -> None:
    def early(rows: pl.LazyFrame) -> float:
        before = rows.filter(pl.col("dt") < FIRST.isoformat())
        return float(before.select(pl.col("sale_amount").sum()).collect().item())

    assert early(copies[RANDOM].rows) < early(tiny.train.lazy())
    assert early(copies[REALISTIC].rows) == pytest.approx(early(tiny.train.lazy()))
