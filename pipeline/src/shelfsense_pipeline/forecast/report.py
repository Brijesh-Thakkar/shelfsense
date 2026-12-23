"""Write the scores of the forecasts as Markdown. Every number comes from `Results`."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Final

import polars as pl

from shelfsense_pipeline.forecast.choose import known_days, score
from shelfsense_pipeline.forecast.metrics import (
    COVERAGE_HIGH,
    COVERAGE_LOW,
    PINBALL,
    WIDTH,
    below,
)
from shelfsense_pipeline.forecast.quantiles import POINT, points
from shelfsense_pipeline.forecast.results import Results
from shelfsense_pipeline.forecast.run import B0, B1, B2, LEARNED, M1, MODELS
from shelfsense_pipeline.forecast.settings import TUNING, ForecastSettings
from shelfsense_pipeline.forecast.truth import PRICES
from shelfsense_pipeline.judge.bootstrap import Score, StoreBootstrap
from shelfsense_pipeline.judge.metrics import COVERAGE, WAPE, WPE
from shelfsense_pipeline.judge.report import signed
from shelfsense_pipeline.profile.report import amount, markdown_table, percent
from shelfsense_pipeline.profile.tiers import TIERS

NAMES: Final[Mapping[str, str]] = {
    B0: "same weekday last week",
    B1: "Similar Scenario Average",
    B2: "LightGBM on raw sales",
    M1: "LightGBM on recovered demand",
}
# The model that should be better comes first.
COMPARED: Final = ((M1, B2), (M1, B1), (M1, B0), (B2, B1), (B1, B0))
type Text = Callable[[float | None], str]


def loss(value: float | None) -> str:
    return amount(value, 4)


def change(value: float | None) -> str:
    return "none" if value is None else f"{value:+.4f}"


def points_of(value: float | None) -> str:
    return "none" if value is None else f"{value * 100:+.2f}"


# How each score is written.
SCORES: Final[Mapping[str, tuple[str, Text]]] = {
    WAPE: ("WAPE", percent),
    WPE: ("WPE", signed),
    PINBALL: ("Pinball loss", loss),
    COVERAGE: ("Coverage of the 80% range", percent),
    WIDTH: ("Width of the range", lambda value: amount(value, 3)),
}


@dataclass(frozen=True, slots=True)
class Page:
    results: Results
    label: str
    cutoffs: Sequence[int]
    commit: str
    revision: str
    settings: ForecastSettings
    bootstrap: StoreBootstrap

    @property
    def days(self) -> str:
        span = self.settings.days_of(self.label)
        return f"Days {span.first} to {span.last}"

    @property
    def known(self) -> dict[str, pl.DataFrame]:
        return {model: known_days(self.results.scored[model]) for model in MODELS}


def written(found: Score, text: Text) -> str:
    if found.low is None or found.high is None:
        return text(found.value)
    return f"{text(found.value)} ({text(found.low)} to {text(found.high)})"


def head(page: Page) -> Iterator[str]:
    yield f"# Forecasts: scores on the {page.label} days"
    use = (
        "Choices are made on these days, so nothing here is a final result."
        if page.label == TUNING
        else "These days are for judging, and every run is listed in `docs/judging-log.md`."
    )
    yield (
        f"Written by `python -m shelfsense_pipeline.forecast --days {page.label}`. **Do not edit "
        "this file by hand**: change the code and run it again."
    )
    model, chosen = page.settings.model, page.results.chosen
    yield (
        f"- **{page.days}.** {use}\n"
        f"- **Cutoffs** {', '.join(map(str, page.cutoffs))}. Each forecasts the "
        f"{page.settings.days_ahead} days after it, for every series, from nothing later than "
        "itself.\n"
        "- **Truth**: total sales of days with no flag in all 24 hours, unless a table says "
        "otherwise (`docs/decisions/0012-how-recovery-is-judged.md`). These are quieter days than "
        "the others.\n"
        "- **WPE** above 0 means that the forecast is too high. **Pinball loss** is the average "
        f"over the {len(page.settings.quantiles)} quantiles, and lower is better. It and the width "
        "are in the scaled units of the dataset.\n"
        f"- **Ranges in brackets** hold the middle {page.bootstrap.confidence:.0%} of "
        f"{len(page.bootstrap.times):,} resamples of whole stores.\n"
        "- **Tiers** are those known on the cutoff (`docs/decisions/0024-scoring-forecasts.md`).\n"
        f"- **Models**: M1 and B2 use the `{chosen.option}` settings, {model.rounds} rounds, and "
        f"learn from the same {model.training_series:,} series. Not calibrated yet.\n"
        f"- Dataset revision `{page.revision}`, code at commit `{page.commit}`."
    )


def overall_section(page: Page) -> Iterator[str]:
    yield "## All models"
    yield f"{page.days}, no flag in all 24 hours, {page.known[M1].height:,} forecasts per model."
    yield markdown_table(
        ["Model", "What it is", *(name for name, _ in SCORES.values())],
        (
            [
                model.upper(),
                NAMES[model],
                *(
                    written(page.bootstrap.score(days, metric), text)
                    for metric, (_, text) in SCORES.items()
                ),
            ]
            for model, days in page.known.items()
        ),
        text_columns=2,
    )
    yield (
        "The difference between two models, on the same resampled stores. Below 0 means that the "
        "first one is better. M1 minus B2 is what recovery is worth on these days."
    )
    yield markdown_table(
        ["Models", "Pinball loss", "WAPE, points"],
        (
            [
                f"{one.upper()} minus {other.upper()}",
                *(
                    written(page.bootstrap.difference(page.known[one], page.known[other], by), text)
                    for by, text in ((PINBALL, change), (WAPE, points_of))
                ),
            ]
            for one, other in COMPARED
        ),
    )


def bias_section(page: Page) -> Iterator[str]:
    """Placed first, because gate G3 will look at it and in-stock days are quieter than others."""
    limits = page.settings.expected_wpe
    chosen = page.results.chosen.point[M1]
    wpe = page.results.points[M1][chosen].wpe
    inside = limits.min <= wpe <= limits.max
    yield "## Is M1 biased on days without a stockout?"
    yield (
        f"The WPE of M1 is **{signed(wpe)}** with its chosen point forecast, the {chosen}. It "
        f"should be from {signed(limits.min)} to {signed(limits.max)}, so it is "
        f"**{'inside' if inside else 'OUTSIDE'}**. This is not the gate, which uses other days."
    )
    yield markdown_table(
        ["Model", "Point forecast", "WAPE", "WPE", ""],
        (
            [
                model.upper(),
                way,
                percent(value.wape, 2),
                f"{value.wpe * 100:+.2f}%",
                "**used**" if way == page.results.chosen.point[model] else "",
            ]
            for model in LEARNED
            for way, value in page.results.points[model].items()
        ),
        text_columns=2,
    )
    for way, value in points(page.settings.quantiles).items():
        days = page.known[M1].with_columns(value.alias(POINT))
        yield f"WPE of M1 with the {way}, by tier and days ahead."
        yield tier_by_horizon(page, days, WPE)


def horizons(page: Page) -> range:
    return range(1, page.settings.days_ahead + 1)


def tier_by_horizon(page: Page, days: pl.DataFrame, metric: str) -> str:
    text = SCORES[metric][1]

    def cells(rows: pl.DataFrame) -> Iterator[str]:
        for ahead in horizons(page):
            part = rows.filter(pl.col("horizon") == ahead)
            yield text(score(part, metric, page.settings)) if part.height else "none"
        yield text(score(rows, metric, page.settings)) if rows.height else "none"

    return markdown_table(
        ["Tier", *map(str, horizons(page)), "all"],
        [
            *([tier, *cells(days.filter(pl.col("tier") == tier))] for tier in TIERS),
            ["all", *cells(days)],
        ],
    )


def choices_section(page: Page) -> Iterator[str]:
    yield "## The choices"
    yield (
        "**Settings.** The lowest pinball loss wins, averaged over B2 and M1, because both must "
        f"use the same settings. {page.days}, no flag in all 24 hours."
    )
    options = page.settings.model.options
    yield markdown_table(
        ["Option", "Leaves", "B2", "M1", "Average", ""],
        (
            [
                option,
                options[option].get("num_leaves", "default"),
                *(f"{found[model]:.5f}" for model in LEARNED),
                f"{fmean(found.values()):.5f}",
                "**picked**" if option == page.results.chosen.option else "",
            ]
            for option, found in page.results.losses.items()
        ),
    )
    yield (
        "**Point forecast.** The lowest WAPE wins. Of all within "
        f"{page.settings.point_tolerance * 100:g} points of it, the one with the WPE closest to 0 "
        "wins. The mean is the plain average of the seven quantiles. The table is in the section "
        "about bias above."
    )


def group_section(page: Page) -> Iterator[str]:
    groupings: dict[str, dict[str, pl.Expr]] = {
        "Days ahead": {str(ahead): pl.col("horizon") == ahead for ahead in horizons(page)},
        "Tier": {tier: pl.col("tier") == tier for tier in TIERS},
        "Price": {price: pl.col("price") == price for price in PRICES},
        "Cutoff": {str(cutoff): pl.col("cutoff") == cutoff for cutoff in page.cutoffs},
    }
    for title, groups in groupings.items():
        yield f"## By {title.lower()}"
        yield f"{page.days}, no flag in all 24 hours."
        yield markdown_table(
            [title, "Model", "Forecasts", *(name for name, _ in SCORES.values())],
            group_lines(page, groups),
            text_columns=2,
        )


def group_lines(page: Page, groups: Mapping[str, pl.Expr]) -> Iterator[list[str]]:
    for label, group in groups.items():
        for model, days in page.known.items():
            part = days.filter(group)
            if part.height:
                scores = (
                    written(page.bootstrap.score(part, metric), text)
                    for metric, (_, text) in SCORES.items()
                )
                yield [label, model.upper(), f"{part.height:,}", *scores]


def coverage_section(page: Page) -> Iterator[str]:
    yield "## Coverage by tier and days ahead"
    yield f"{page.days}, no flag in all 24 hours. The share of days inside the 80% range."
    for model in LEARNED:
        yield f"{model.upper()}:"
        yield tier_by_horizon(page, page.known[model], COVERAGE)
    yield "The share of days at or below each quantile. A perfect forecast gives the header."
    levels = page.settings.quantiles
    yield markdown_table(
        ["Model", *(percent(level, 0) for level in levels)],
        (
            [
                model.upper(),
                *(percent(score(days, below(level), page.settings)) for level in levels),
            ]
            for model, days in page.known.items()
        ),
    )


def stockout_section(page: Page) -> Iterator[str]:
    yield "## Coverage when stock ran out"
    yield (
        "On a day with a flag, demand is at least the sales, and no one knows how much more. Sales "
        "above the range are a definite miss. Every other such day is unknown: a miss for the low "
        "end, and a hit for the high end (FC-6). So on these days alone the low end is always 0%, "
        "and only the high end says something."
    )
    flagged = ~pl.col("never_flagged")
    groups = {
        "flagged only at night": flagged & ~pl.col("day_stockout"),
        "stockout in hours 6 to 21": pl.col("day_stockout"),
        "any flag": flagged,
        "all days": pl.lit(True),
    }

    def lines() -> Iterator[list[str]]:
        for label, group in groups.items():
            for model, days in page.results.scored.items():
                part = days.filter(group)
                if part.height:
                    ends = (
                        percent(score(part, end, page.settings))
                        for end in (COVERAGE_LOW, COVERAGE_HIGH)
                    )
                    yield [label, model.upper(), f"{part.height:,}", " to ".join(ends)]

    yield markdown_table(
        [f"{page.days}", "Model", "Forecasts", "Coverage"], lines(), text_columns=2
    )


def history_section(page: Page) -> Iterator[str]:
    yield "## Do early cutoffs suffer from a short history?"
    yield (
        "The longest features need 28 days. Training rows made before that lack them. Forecasts "
        "never do, because every cutoff is later. The pinball loss is divided by the average truth "
        "here, because sales grow from cutoff to cutoff."
    )

    def lines() -> Iterator[list[str]]:
        for cutoff, (rows, share) in page.results.short_history.items():
            week = {
                model: days.filter(pl.col("cutoff") == cutoff) for model, days in page.known.items()
            }
            yield [
                str(cutoff),
                f"{rows:,}",
                percent(share),
                *(
                    percent(
                        score(days, PINBALL, page.settings)
                        / days.select(pl.col("truth").mean()).item()
                    )
                    for days in week.values()
                ),
            ]

    yield markdown_table(
        [
            *("Cutoff", "Training rows", "Without 28 days of history"),
            *(f"Loss of {model.upper()}" for model in MODELS),
        ],
        lines(),
    )


def render(page: Page) -> str:
    sections = [head, bias_section, overall_section]
    if page.label == TUNING:
        sections.append(choices_section)
    sections += [group_section, coverage_section, stockout_section, history_section]
    return "\n\n".join(part for section in sections for part in section(page)) + "\n"
