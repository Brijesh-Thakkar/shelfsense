"""Every rule must catch one broken example, and clean data must break none."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from shelfsense_pipeline.dataset.manifest import SPLITS, Split
from shelfsense_pipeline.dataset.settings import Counts, load_settings
from shelfsense_pipeline.dataset.validate import Finding, Report, Skipped, validate
from shelfsense_pipeline.schema import SALES_SCHEMA
from shelfsense_pipeline.synthetic.generate import Dataset

REAL = load_settings(Path(__file__).parents[2] / "config" / "data.yaml").validation
# The `clean` fixture below: two series of one store.
SETTINGS = replace(REAL, counts=Counts(series=2, cities=1, stores=1, products=2))
ROWS = 180
DAYS = SETTINGS.periods["train"].days()

type Row = dict[str, Any]


@pytest.fixture(scope="session")
def clean(tiny: Dataset) -> pl.DataFrame:
    """Two series of one store, for all 90 days, with ordinary discounts."""
    series = tiny.train.select("store_id", "product_id").unique(maintain_order=True).head(2)
    assert series["store_id"].n_unique() == 1
    return tiny.train.join(series, on=["store_id", "product_id"], how="semi").with_columns(
        discount=pl.lit(1.0)
    )


def errors(frame: pl.DataFrame, rows: int | None = None) -> list[Finding]:
    """Expect the rows that are there, unless a test is about the number of rows."""
    expected = frame.height if rows is None else rows
    return list(validate(frame.lazy(), expected, DAYS, SETTINGS).errors)


def with_changed_row(
    clean: pl.DataFrame, change: Callable[[Row], None]
) -> tuple[Row, list[Finding]]:
    """Break the first row that has a sale and a counted out-of-stock hour."""
    rows = clean.to_dicts()
    row = next(row for row in rows if row["sale_amount"] > 0 and row["stock_hour6_22_cnt"] > 0)
    change(row)
    return row, errors(pl.DataFrame(rows, schema=SALES_SCHEMA))


def key_of(frame: pl.DataFrame, index: int) -> str:
    row = frame.row(index, named=True)
    return f"store_id {row['store_id']}, product_id {row['product_id']}, dt {row['dt']}"


@pytest.mark.parametrize("split", SPLITS)
def test_clean_synthetic_data_breaks_only_the_totals_of_the_real_files(
    tiny: Dataset, split: Split
) -> None:
    frame = tiny.train if split == "train" else tiny.eval
    days = REAL.periods[split].days()

    found = validate(frame.lazy(), 4_500_000, days, REAL).errors

    assert [finding.rule.split(" is ")[0] for finding in found] == [
        "number of rows",
        "number of series",
        "number of cities",
        "number of stores",
        "number of products",
    ]


def test_wrong_totals_are_caught(clean: pl.DataFrame) -> None:
    """Move the second series to another store and city, under the product of the first."""
    second = pl.int_range(pl.len()) >= 90
    moved = clean.with_columns(
        city_id=pl.when(second).then(99).otherwise("city_id"),
        store_id=pl.when(second).then(99).otherwise("store_id"),
        product_id=pl.col("product_id").first(),
    )

    assert errors(moved, ROWS + 5) == [
        Finding("number of rows is 180, expected 185", 5),
        Finding("number of cities is 2, expected 1", 1),
        Finding("number of stores is 2, expected 1", 1),
        Finding("number of products is 1, expected 2", 1),
    ]


def test_a_series_that_is_gone_is_caught(clean: pl.DataFrame) -> None:
    assert errors(clean.head(90), ROWS) == [
        Finding("number of rows is 90, expected 180", 90),
        Finding("number of series is 1, expected 2", 1),
        Finding("number of products is 1, expected 2", 1),
    ]


def set_to(name: str, value: object) -> Callable[[Row], None]:
    return lambda row: row.update({name: value})


def set_hour(name: str, value: object, hour: int = 0) -> Callable[[Row], None]:
    return lambda row: row[name].__setitem__(hour, value)


def shorten(name: str) -> Callable[[Row], None]:
    return lambda row: row.update({name: row[name][:-1]})


def negative_sales(row: Row) -> None:
    row["hours_sale"] = [-0.1] + [0.0] * 23
    row["sale_amount"] = -0.1


SUM = "sale_amount different from the sum of hours_sale"
COUNT = "stock_hour6_22_cnt different from the flags"


@pytest.mark.parametrize(
    ("change", "rules"),
    [
        (set_to("discount", None), ["missing value in discount"]),
        (set_to("precpt", float("nan")), ["missing value in precpt", "precpt outside 0 to inf"]),
        (set_to("city_id", None), ["missing value in city_id"]),
        (set_to("hours_sale", None), ["missing value in hours_sale"]),
        (set_hour("hours_stock_status", None), ["missing value in hours_stock_status"]),
        (set_hour("hours_sale", None, 23), ["missing value in hours_sale"]),
        (shorten("hours_sale"), ["hours_sale without 24 values"]),
        (shorten("hours_stock_status"), ["hours_stock_status without 24 values"]),
        (set_hour("hours_stock_status", 2), ["hours_stock_status other than 0 or 1"]),
        (set_hour("hours_stock_status", -1), ["hours_stock_status other than 0 or 1"]),
        (set_to("holiday_flag", 2), ["holiday_flag other than 0 or 1"]),
        (set_to("activity_flag", -1), ["activity_flag other than 0 or 1"]),
        (negative_sales, ["sale_amount outside 0 to inf", "hours_sale outside 0 to inf"]),
        (set_to("discount", -0.1), ["discount outside 0 to inf"]),
        (set_to("precpt", -0.1), ["precpt outside 0 to inf"]),
        (set_to("avg_temperature", 61.0), ["avg_temperature outside -60 to 60"]),
        (set_to("avg_humidity", 100.1), ["avg_humidity outside 0 to 100"]),
        (set_to("avg_wind_level", -1.0), ["avg_wind_level outside 0 to inf"]),
        (lambda row: row.update(sale_amount=row["sale_amount"] + 0.01), [SUM]),
        (lambda row: row.update(stock_hour6_22_cnt=row["stock_hour6_22_cnt"] - 1), [COUNT]),
    ],
)
def test_each_broken_row_is_caught(
    clean: pl.DataFrame, change: Callable[[Row], None], rules: list[str]
) -> None:
    row, found = with_changed_row(clean, change)

    key = f"store_id {row['store_id']}, product_id {row['product_id']}, dt {row['dt']}"
    assert found == [Finding(rule, 1, [key]) for rule in rules]


def test_float_rounding_is_not_an_error(clean: pl.DataFrame) -> None:
    _, found = with_changed_row(
        clean, lambda row: row.update(sale_amount=row["sale_amount"] + 1e-12)
    )

    assert found == []


@pytest.mark.parametrize("value", ["2024-06-26", "2024-3-28", "yesterday"])
def test_a_wrong_date_is_caught(clean: pl.DataFrame, value: str) -> None:
    row, found = with_changed_row(clean, set_to("dt", value))

    series = f"store_id {row['store_id']}, product_id {row['product_id']}"
    assert found[0] == Finding("dt outside 2024-03-28 to 2024-06-25", 1, [f"{series}, dt {value}"])
    assert [(finding.rule, finding.count) for finding in found[1:]] == [("missing day", 1)]


def test_duplicate_keys_are_caught(clean: pl.DataFrame) -> None:
    found = errors(pl.concat([clean, clean[[4]], clean[[4]], clean[[100]]]))

    assert found == [Finding("duplicate key", 3, [key_of(clean, 4), key_of(clean, 100)])]


def test_missing_days_are_caught(clean: pl.DataFrame) -> None:
    gaps = [0, 7, 8, 179]  # The first day, two in the middle and the last day.
    kept = clean.with_row_index().filter(~pl.col("index").is_in(gaps)).drop("index")

    assert errors(kept) == [Finding("missing day", 4, [key_of(clean, gap) for gap in gaps[:3]])]


def test_a_missing_key_is_caught(clean: pl.DataFrame) -> None:
    _, found = with_changed_row(clean, set_to("dt", None))

    assert [(finding.rule, finding.count) for finding in found] == [
        ("missing value in dt", 1),
        ("missing day", 1),
    ]


def test_every_problem_is_reported_with_at_most_three_examples(clean: pl.DataFrame) -> None:
    found = errors(clean.with_columns(holiday_flag=pl.lit(2, pl.Int32), avg_humidity=pl.lit(-1.0)))

    assert [(finding.rule, finding.count) for finding in found] == [
        ("holiday_flag other than 0 or 1", 180),
        ("avg_humidity outside 0 to 100", 180),
    ]
    assert all(len(finding.examples) == 3 for finding in found)


def test_a_wrong_schema_is_caught_and_other_rules_still_run(clean: pl.DataFrame) -> None:
    broken = clean.drop("precpt").with_columns(
        extra=pl.lit(1), discount=pl.lit("1.0"), holiday_flag=pl.lit(2, pl.Int32)
    )

    report = validate(broken.lazy(), ROWS, DAYS, SETTINGS)

    assert not report.passed
    assert [finding.rule for finding in report.errors] == [
        "schema: discount is String, expected Float64",
        "schema: precpt is missing",
        "schema: extra is not expected",
        "holiday_flag other than 0 or 1",
    ]
    assert report.skipped == [
        Skipped("missing value in discount", "missing or wrong type: discount"),
        Skipped("missing value in precpt", "missing or wrong type: precpt"),
        Skipped("discount outside 0 to inf", "missing or wrong type: discount"),
        Skipped("precpt outside 0 to inf", "missing or wrong type: precpt"),
        Skipped("discount equal to 0", "missing or wrong type: discount"),
        Skipped("discount above 1", "missing or wrong type: discount"),
    ]


TOTALS = [f"number of {name}" for name in ("rows", "cities", "series", "stores", "products")]


@pytest.mark.parametrize(
    ("column", "rules"),
    [
        ("city_id", ["missing value in city_id", *TOTALS]),
        ("store_id", ["missing value in store_id", "duplicate key", "missing day", *TOTALS]),
    ],
)
def test_skipped_rules_about_many_rows_are_named(
    clean: pl.DataFrame, column: str, rules: list[str]
) -> None:
    broken = clean.with_columns(pl.col(column).cast(pl.String))
    report = validate(broken.lazy(), ROWS, DAYS, SETTINGS)

    assert report.skipped == [Skipped(rule, f"missing or wrong type: {column}") for rule in rules]


def test_a_full_run_skips_nothing_and_passes(clean: pl.DataFrame) -> None:
    report = validate(clean.lazy(), ROWS, DAYS, SETTINGS)

    assert report == Report(errors=[], oddities=[], skipped=[])
    assert report.passed


def test_a_skipped_rule_alone_is_not_a_pass() -> None:
    assert not Report(errors=[], oddities=[], skipped=[Skipped("rule", "reason")]).passed


def test_another_column_order_is_caught(clean: pl.DataFrame) -> None:
    found = errors(clean.select(reversed(clean.columns)))

    assert found == [Finding("schema: the columns are in another order", 1)]


def test_strange_discounts_are_counted_but_are_not_errors(clean: pl.DataFrame) -> None:
    rows = clean.to_dicts()
    for row, discount in zip(rows, [0.0, 0.0, 1.2], strict=False):
        row["discount"] = discount
    report = validate(pl.DataFrame(rows, schema=SALES_SCHEMA).lazy(), ROWS, DAYS, SETTINGS)

    assert report.errors == []
    assert [(finding.rule, finding.count) for finding in report.oddities] == [
        ("discount equal to 0", 2),
        ("discount above 1", 1),
    ]
