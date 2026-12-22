"""Find every problem in one file, each with a count and a few example keys."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.rules import ODDITY_RULES, error_rules
from shelfsense_pipeline.dataset.settings import Counts, ValidationSettings
from shelfsense_pipeline.schema import SALES_SCHEMA

SERIES: Final = ("store_id", "product_id")
KEY: Final = (*SERIES, "dt")

# The columns needed by the rules that look at many rows together.
SERIES_RULES: Final = {"duplicate key": {*KEY}, "missing day": {*KEY}}
TOTAL_RULES: Final = {
    f"number of {name}": {*KEY, "city_id"}
    for name in ("rows", "cities", "series", "stores", "products")
}


@dataclass(frozen=True, slots=True)
class Finding:
    """One broken rule. Examples are keys only, so a report never shows any sales."""

    rule: str
    count: int
    examples: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class Skipped:
    """A rule that could not run, so nothing is known about it."""

    rule: str
    reason: str


@dataclass(frozen=True, slots=True)
class Report:
    errors: Sequence[Finding]
    oddities: Sequence[Finding]
    skipped: Sequence[Skipped]

    @property
    def passed(self) -> bool:
        """Every rule ran and none was broken. Oddities are allowed."""
        return not self.errors and not self.skipped


def describe_keys(keys: pl.DataFrame) -> list[str]:
    return [", ".join(f"{name} {value}" for name, value in row.items()) for row in keys.to_dicts()]


def check_schema(found: pl.Schema) -> Iterator[Finding]:
    for name, dtype in SALES_SCHEMA.items():
        if name not in found:
            yield Finding(f"schema: {name} is missing", 1)
        elif found[name] != dtype:
            yield Finding(f"schema: {name} is {found[name]}, expected {dtype}", 1)
    for name in found.keys() - SALES_SCHEMA.keys():
        yield Finding(f"schema: {name} is not expected", 1)
    if found.keys() == SALES_SCHEMA.keys() and list(found) != list(SALES_SCHEMA):
        yield Finding("schema: the columns are in another order", 1)


def find_skipped(needs: Mapping[str, set[str]], usable: set[str]) -> Iterator[Skipped]:
    """A rule cannot run when a column it needs is missing or has the wrong type."""
    for rule, columns in needs.items():
        if unusable := sorted(columns - usable):
            yield Skipped(rule, f"missing or wrong type: {', '.join(unusable)}")


def check_rows(
    rows: pl.LazyFrame, rules: Mapping[str, pl.Expr], usable: set[str], max_examples: int
) -> Iterator[Finding]:
    """Count every rule in one pass, then look up examples only for the broken ones."""
    # `find_skipped` reports the rules left out here.
    possible = {
        name: rule for name, rule in rules.items() if usable.issuperset(rule.meta.root_names())
    }
    if not possible:
        return
    counts = rows.select(
        rule.fill_null(False).sum().alias(name) for name, rule in possible.items()
    ).collect(engine="streaming")
    key = [name for name in KEY if name in usable]
    for name, count in counts.to_dicts()[0].items():
        if count:
            broken = rows.filter(possible[name]).select(key).head(max_examples)
            yield Finding(name, count, describe_keys(broken.collect(engine="streaming")))


def count_days(rows: pl.LazyFrame, days: Sequence[str]) -> pl.DataFrame:
    """One line per series, so later steps work on a small table and not on every row."""
    dt = pl.col("dt")
    return (
        rows.group_by(SERIES)
        .agg(
            repeated=pl.len() - dt.n_unique(),
            missing=len(days) - dt.filter(dt.is_in(days)).n_unique(),
        )
        .sort(SERIES)
        .collect(engine="streaming")
    )


def check_series(
    rows: pl.LazyFrame, series: pl.DataFrame, days: Sequence[str], max_examples: int
) -> Iterator[Finding]:
    """Each series must have every day exactly once."""
    if repeated := int(series["repeated"].sum()):
        some = series.filter(pl.col("repeated") > 0).head(max_examples).lazy().select(SERIES)
        keys = rows.join(some, on=SERIES, how="semi", nulls_equal=True).group_by(KEY).len()
        examples = keys.filter(pl.col("len") > 1).select(KEY).sort(KEY).head(max_examples)
        yield Finding("duplicate key", repeated, describe_keys(examples.collect()))
    if missing := int(series["missing"].sum()):
        some = series.filter(pl.col("missing") > 0).head(max_examples).lazy().select(SERIES)
        wanted = some.join(pl.LazyFrame({"dt": days}), how="cross")
        absent = wanted.join(rows, on=KEY, how="anti", nulls_equal=True)
        examples = absent.sort(KEY).head(max_examples)
        yield Finding("missing day", missing, describe_keys(examples.collect(engine="streaming")))


def check_totals(
    rows: pl.LazyFrame, series: pl.DataFrame, expected_rows: int, counts: Counts
) -> Iterator[Finding]:
    """The file as a whole must have the expected size."""
    totals = rows.select(rows=pl.len(), cities=pl.col("city_id").drop_nulls().n_unique())
    found = {
        **totals.collect(engine="streaming").to_dicts()[0],
        "series": series.height,
        "stores": series["store_id"].drop_nulls().n_unique(),
        "products": series["product_id"].drop_nulls().n_unique(),
    }
    for name, expected in {"rows": expected_rows, **asdict(counts)}.items():
        if found[name] != expected:
            difference = abs(found[name] - expected)
            yield Finding(f"number of {name} is {found[name]}, expected {expected}", difference)


def validate(
    rows: pl.LazyFrame, expected_rows: int, days: Sequence[str], settings: ValidationSettings
) -> Report:
    schema = rows.collect_schema()
    usable = {name for name, dtype in SALES_SCHEMA.items() if schema.get(name) == dtype}
    limit = settings.max_examples
    rules = error_rules(settings, days)
    errors = [*check_schema(schema), *check_rows(rows, rules, usable, limit)]
    if usable.issuperset(KEY):
        series = count_days(rows, days)
        errors += check_series(rows, series, days, limit)
        if "city_id" in usable:
            errors += check_totals(rows, series, expected_rows, settings.counts)
    needs = {name: set(rule.meta.root_names()) for name, rule in {**rules, **ODDITY_RULES}.items()}
    return Report(
        errors=errors,
        oddities=list(check_rows(rows, ODDITY_RULES, usable, limit)),
        skipped=list(find_skipped({**needs, **SERIES_RULES, **TOTAL_RULES}, usable)),
    )
