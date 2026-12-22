"""Find every problem in one file, each with a count and a few example keys."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.rules import ODDITY_RULES, error_rules
from shelfsense_pipeline.dataset.settings import ValidationSettings
from shelfsense_pipeline.schema import SALES_SCHEMA

KEY: Final = ("store_id", "product_id", "dt")


@dataclass(frozen=True, slots=True)
class Finding:
    """One broken rule. Examples are keys only, so a report never shows any sales."""

    rule: str
    count: int
    examples: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class Report:
    errors: Sequence[Finding]
    oddities: Sequence[Finding]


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


def check_rows(
    rows: pl.LazyFrame, rules: Mapping[str, pl.Expr], usable: set[str], max_examples: int
) -> Iterator[Finding]:
    """Count every rule in one pass, then look up examples only for the broken ones."""
    # A rule cannot run on a missing or mistyped column. The schema check already reports those.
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


def validate(rows: pl.LazyFrame, days: Sequence[str], settings: ValidationSettings) -> Report:
    schema = rows.collect_schema()
    usable = {name for name, dtype in SALES_SCHEMA.items() if schema.get(name) == dtype}
    limit = settings.max_examples
    return Report(
        errors=[
            *check_schema(schema),
            *check_rows(rows, error_rules(settings, days), usable, limit),
        ],
        oddities=list(check_rows(rows, ODDITY_RULES, usable, limit)),
    )
