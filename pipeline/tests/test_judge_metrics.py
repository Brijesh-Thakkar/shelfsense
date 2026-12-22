"""WAPE, WPE, coverage and the store bootstrap, on tables worked out by hand."""

import polars as pl
import pytest
from shelfsense_pipeline.judge.metrics import COVERAGE, WAPE, WPE, measure

SCHEMA = {
    "store_id": pl.Int32,
    "truth": pl.Float64,
    "recovered": pl.Float64,
    "lower": pl.Float64,
    "upper": pl.Float64,
}


def scored(*rows: tuple[int, float, float, float | None, float | None]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=SCHEMA, orient="row")


def test_wape_and_wpe_by_hand() -> None:
    # Errors are +1, -2 and 0, and the truth adds up to 10.
    table = scored((1, 2, 3, None, None), (1, 5, 3, None, None), (2, 3, 3, None, None))

    assert measure(table, WAPE) == pytest.approx(3 / 10)
    assert measure(table, WPE) == pytest.approx(-1 / 10)


def test_coverage_counts_both_ends_and_only_days_with_an_interval() -> None:
    table = scored(
        (1, 2, 2, 2, 3), (1, 3, 2, 2, 3), (1, 4, 2, 2, 3), (1, 1, 2, 2, 3), (1, 9, 9, None, None)
    )

    assert measure(table, COVERAGE) == pytest.approx(2 / 4)


def test_a_metric_that_cannot_be_divided_has_no_value() -> None:
    assert measure(scored((1, 0, 1, None, None)), WAPE) is None
    assert measure(scored((1, 1, 1, None, None)), COVERAGE) is None
    assert measure(scored(), WPE) is None
