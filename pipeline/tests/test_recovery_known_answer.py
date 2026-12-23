"""TEST-3: on synthetic data the true hourly pattern is known, and so is demand on full days."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.judge.metrics import COVERAGE, WAPE, WPE, measure
from shelfsense_pipeline.recovery.groups import make_groups
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.pattern import learn_pattern
from shelfsense_pipeline.recovery.recover import recover
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.config import SyntheticConfig, load_config
from shelfsense_pipeline.synthetic.demand import hour_shares
from shelfsense_pipeline.synthetic.generate import generate

CONFIG = Path(__file__).parents[2] / "config"
FROZEN = load_recovery_settings(CONFIG / "recovery.yaml")
# R3 learns from fewer hours here, to save time. The other methods keep their settings.
SETTINGS = replace(FROZEN, r3=replace(FROZEN.r3, hours_per_day=2000))
CUTOFF = date(2024, 6, 25)
# The share of one hour in one day varies by about 0.15, so an average of 1,000 days is still off by
# about 0.005 by chance. Smaller groups are too noisy to judge one by one.
ENOUGH_DAYS = 1000


@pytest.fixture(scope="module")
def config() -> SyntheticConfig:
    return load_config(CONFIG / "synthetic.yaml", "small")


@pytest.fixture(scope="module")
def rows(config: SyntheticConfig) -> pl.DataFrame:
    return generate(config, np.random.default_rng(config.seed)).train


def test_the_learned_pattern_is_close_to_the_true_one(
    config: SyntheticConfig, rows: pl.DataFrame
) -> None:
    """Every group has the same true pattern here. The busiest hour holds 8.7% of a day."""
    history = read_history(rows.lazy(), CUTOFF)
    pattern = learn_pattern(history, make_groups(history, SETTINGS.store_clusters), SETTINGS)
    true = hour_shares(config.demand)

    day_type_error = np.abs(pattern.by_day_type - true).max()
    enough = pattern.days.ravel() >= ENOUGH_DAYS
    group_error = np.abs(pattern.by_group[enough] - true).max()

    print(f"{pattern.days.sum()} days: off by {day_type_error:.4f} and {group_error:.4f} at most")
    assert enough.sum() >= 5
    assert day_type_error < 0.01
    assert group_error < 0.015


def test_r1_returns_actual_sales_exactly_without_a_stockout(rows: pl.DataFrame) -> None:
    in_stock = rows.filter(pl.col("hours_stock_status").list.sum() == 0).select(
        "store_id", "product_id", pl.col("dt").str.to_date(), "sale_amount"
    )
    recovered = recover(rows.lazy(), CUTOFF, "r1", SETTINGS)

    both = in_stock.join(
        recovered.cast({"store_id": pl.Int64, "product_id": pl.Int64}),
        on=["store_id", "product_id", "dt"],
        maintain_order="left",
    )

    assert both.height == in_stock.height > 10_000
    assert (both["observed_share"] == 1).all()
    assert both["recovered"].equals(both["sale_amount"])
    assert recovered.filter(pl.col("recovered") > pl.col("actual_sales")).height > 10_000


@pytest.fixture(scope="module")
def truth(config: SyntheticConfig) -> pl.DataFrame:
    """The demand that customers really had, which no method may see."""
    data = generate(config, np.random.default_rng(config.seed))
    return data.true_demand.select(
        pl.col("store_id", "product_id").cast(pl.Int32),
        pl.col("dt").str.to_date(),
        truth=pl.col("demand_amount"),
    )


@pytest.mark.parametrize("model", ["r2", "r3"])
def test_a_model_comes_close_to_true_demand(
    rows: pl.DataFrame, truth: pl.DataFrame, model: str
) -> None:
    """On all days with a stockout from the first model on, in total and day by day."""
    totals, errors = {}, {}
    for method in ("r0", "r1", model):
        found = recover(rows.lazy(), CUTOFF, method, SETTINGS).join(
            truth, on=["store_id", "product_id", "dt"], validate="1:1"
        )
        hidden = found.filter(pl.col("observed_share") < 1, pl.col("dt") >= date(2024, 4, 18))
        assert hidden.height > 10_000
        totals[method], errors[method] = measure(hidden, WPE) or 0, measure(hidden, WAPE) or 0
        coverage = measure(hidden, COVERAGE)

        shown = "none" if coverage is None else f"{coverage:.1%}"
        print(f"{method}: total {totals[method]:+.1%}, WAPE {errors[method]:.1%}, range {shown}")

    assert abs(totals[model]) < abs(totals["r0"])
    assert errors[model] < min(errors["r0"], errors["r1"])
    # R3 cannot see that a day is busy, so its total stays too low.
    if model == "r2":
        assert abs(totals["r2"]) < 0.05
