"""R2 as a whole, on synthetic data."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.recovery.gamma_poisson import (
    AVERAGE,
    MODEL,
    Belief,
    fit,
    learn_belief,
    recover_mean,
)
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.method import Evidence
from shelfsense_pipeline.recovery.recover import recover, weigh
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.generate import Dataset

SETTINGS = load_recovery_settings(Path(__file__).parents[2] / "config" / "recovery.yaml")
CUTOFF = date(2024, 5, 28)


@pytest.fixture(scope="module")
def recovered(tiny: Dataset) -> pl.DataFrame:
    return recover(tiny.train.lazy(), CUTOFF, "r2", SETTINGS)


@pytest.fixture(scope="module")
def evidence(tiny: Dataset) -> Evidence:
    return weigh(read_history(tiny.train.lazy(), CUTOFF), SETTINGS, SETTINGS.exposure_of("r2"))


@pytest.fixture(scope="module")
def belief(evidence: Evidence) -> Belief:
    return learn_belief(evidence, SETTINGS)


def test_days_without_a_stockout_return_actual_sales_in_every_draw(recovered: pl.DataFrame) -> None:
    in_full = recovered.filter(pl.col("observed_share") == 1)

    assert in_full.height > 100
    for name in ("recovered", "lower", "upper"):
        assert in_full[name].equals(in_full["actual_sales"])
    draws = np.array(in_full["draws"].to_list())
    assert draws.shape == (in_full.height, len(SETTINGS.seeds))
    assert (draws == in_full["actual_sales"].to_numpy()[:, None]).all()


def test_no_draw_is_below_actual_sales_and_the_range_is_in_order(recovered: pl.DataFrame) -> None:
    hidden = recovered.filter(pl.col("observed_share") < 1)

    draws = np.array(hidden["draws"].to_list())
    assert (draws >= hidden["actual_sales"].to_numpy()[:, None]).all()
    assert (hidden["actual_sales"] <= hidden["lower"]).all()
    assert (hidden["lower"] <= hidden["upper"]).all()
    assert (hidden["lower"] < hidden["upper"]).sum() > hidden.height / 2
    assert np.std(draws, axis=1).mean() > 0


def test_the_same_run_twice_gives_the_same_table(tiny: Dataset, recovered: pl.DataFrame) -> None:
    assert recover(tiny.train.lazy(), CUTOFF, "r2", SETTINGS).equals(recovered)


def test_the_basis_says_where_expected_demand_came_from(recovered: pl.DataFrame) -> None:
    first_model_day = date(2024, 4, 18)
    hidden = recovered.filter(pl.col("observed_share") < 1)

    late = hidden.filter(pl.col("dt") >= first_model_day)
    early = hidden.filter(pl.col("dt") < first_model_day, pl.col("dt") > date(2024, 3, 28))
    assert late["basis"].unique().to_list() == [MODEL]
    assert AVERAGE in early["basis"].to_list()
    assert MODEL not in early["basis"].to_list()


def test_the_first_day_gets_the_answer_of_r1(tiny: Dataset, recovered: pl.DataFrame) -> None:
    exposure = {"r1": SETTINGS.exposure_of("r2"), "r2": SETTINGS.exposure_of("r2")}
    settings = replace(SETTINGS, last_hour_exposure=exposure)
    scaled = recover(tiny.train.lazy(), CUTOFF, "r1", settings)

    first = pl.col("dt") == date(2024, 3, 28)
    assert recovered.filter(first)["recovered"].equals(scaled.filter(first)["recovered"])


def test_one_k_or_one_per_tier_uses_the_same_expected_demand(
    evidence: Evidence, belief: Belief
) -> None:
    one, by_tier = (
        fit(evidence, belief, SETTINGS, trust_by_tier=by_tier) for by_tier in (False, True)
    )

    assert one.belief is by_tier.belief
    assert np.unique(one.trust_of_day).tolist() == [one.trust.overall]
    assert set(by_tier.trust_of_day) <= set(by_tier.trust.by_group)


def test_a_day_with_nothing_expected_uses_the_other_answer(evidence: Evidence) -> None:
    nothing = np.full(len(evidence.group), np.nan)
    ones = np.ones(len(nothing))

    found = recover_mean(evidence, nothing, ones, ones * 1000)

    hidden = evidence.observed_share < 1
    assert (found[hidden] == 1000).all()
    assert np.array_equal(found[~hidden], evidence.actual_sales[~hidden])
