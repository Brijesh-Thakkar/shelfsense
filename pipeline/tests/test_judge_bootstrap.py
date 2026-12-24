"""The store bootstrap, on tables small enough to work out by hand."""

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.gates.settings import Bootstrap
from shelfsense_pipeline.judge.bootstrap import Score, StoreBootstrap
from shelfsense_pipeline.judge.metrics import COVERAGE, WAPE, WPE

SETTINGS = Bootstrap(resamples=4000, seed=1, minimum_stores=2)
# Store 1 is off by 1 of 10, and store 2 by 5 of 10.
TRUTH = {"store_id": [1, 1, 2], "truth": [4.0, 6.0, 10.0]}


def scored(recovered: list[float]) -> pl.DataFrame:
    empty = pl.lit(None, pl.Float64)
    return pl.DataFrame({**TRUTH, "recovered": recovered}).with_columns(lower=empty, upper=empty)


METHOD = scored([5, 6, 5])


def make(settings: Bootstrap = SETTINGS, confidence: float = 0.95) -> StoreBootstrap:
    return StoreBootstrap.draw(METHOD["store_id"], settings, confidence)


def test_a_resample_draws_whole_stores() -> None:
    bootstrap = make()

    assert (bootstrap.times.sum(axis=1) == 2).all()
    # Two stores drawn with replacement: both once, or one of them twice. Nothing in between.
    values = bootstrap.resample(METHOD, WAPE)
    found, counts = np.unique(values.round(6), return_counts=True)
    assert found.tolist() == [0.1, 0.3, 0.5]
    assert counts / len(values) == pytest.approx([0.25, 0.5, 0.25], abs=0.03)


def test_the_interval_holds_the_middle_of_the_resamples() -> None:
    score = make().score(METHOD, WAPE)

    assert score.value == pytest.approx(6 / 20)
    assert [score.low, score.high] == pytest.approx([0.1, 0.5])
    # The middle 40% of the resamples all hold both stores.
    narrow = make(confidence=0.4).score(METHOD, WPE)
    assert [narrow.low, narrow.high] == pytest.approx([-0.2, -0.2])


def test_two_methods_are_compared_on_the_same_stores() -> None:
    # Always 0.1 worse in WAPE, in every store. Resampled apart, the difference would vary a lot.
    worse = scored([5, 7, 4])

    score = make().difference(worse, METHOD, WAPE)

    for end in (score.value, score.low, score.high):
        assert end == pytest.approx(0.1)


def test_the_same_seed_gives_the_same_interval() -> None:
    assert make().score(METHOD, WAPE) == make().score(METHOD, WAPE)


def test_too_few_stores_give_a_value_without_an_interval() -> None:
    one_store = METHOD.filter(pl.col("store_id") == 1)

    assert make().score(one_store, WAPE) == Score(1 / 10)
    assert make().score(METHOD, COVERAGE) == Score(None)
    assert make().difference(METHOD, METHOD, COVERAGE) == Score(None)


def test_a_store_without_days_in_the_group_is_left_out_of_its_resamples() -> None:
    """A resample that drew only stores without such days has no value, and is skipped."""
    settings = Bootstrap(resamples=100, seed=1, minimum_stores=1)
    one_store = METHOD.filter(pl.col("store_id") == 1)

    score = make(settings).score(one_store, WAPE)

    assert np.isnan(make(settings).resample(one_store, WAPE)).any()
    assert [score.low, score.high] == pytest.approx([0.1, 0.1])


def test_a_caller_can_bring_its_own_metrics() -> None:
    truth = pl.col("truth")
    share = {"small": ((truth < 5).cast(pl.Float64), truth.is_not_null().cast(pl.Float64))}
    bootstrap = StoreBootstrap.draw(METHOD["store_id"], SETTINGS, 0.95, share)

    # One day of the two in store 1, and none in store 2.
    score = bootstrap.score(METHOD, "small")

    assert score.value == pytest.approx(1 / 3)
    assert [score.low, score.high] == pytest.approx([0, 1 / 2])
    assert bootstrap.difference(METHOD, METHOD, "small") == Score(0, 0, 0)
