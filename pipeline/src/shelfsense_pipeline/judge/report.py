"""Write the scores of demand recovery as Markdown. Every number comes from `Results`."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import polars as pl

from shelfsense_pipeline.gates.settings import GateSettings
from shelfsense_pipeline.judge.bootstrap import Score, StoreBootstrap
from shelfsense_pipeline.judge.compare import run_out_table
from shelfsense_pipeline.judge.copies import FULL_DAYS, RANDOM, REALISTIC
from shelfsense_pipeline.judge.metrics import COVERAGE, WAPE, WPE, measure
from shelfsense_pipeline.judge.results import Plan, Results
from shelfsense_pipeline.judge.settings import JudgeSettings
from shelfsense_pipeline.profile.report import amount, markdown_table, percent
from shelfsense_pipeline.profile.tiers import TIERS
from shelfsense_pipeline.recovery.groups import CATEGORY
from shelfsense_pipeline.recovery.settings import RecoverySettings

JUDGING: Final = "judging"
TITLES: Final[Mapping[str, str]] = {
    REALISTIC: "Realistic hiding: pretend run-outs",
    RANDOM: "Random hiding, like the official code",
    FULL_DAYS: "Full-day stockouts",
}
# The better method should be the first of each pair.
COMPARED: Final = (
    *(("r1", "r0"), ("r2", "r0"), ("r2", "r1")),
    *(("r3", "r0"), ("r3", "r1"), ("r2", "r3")),
)
NOT_ZERO: Final = ~pl.col("zero_discount")


def signed(share: float | None) -> str:
    return "none" if share is None else f"{share * 100:+.1f}%"


def with_interval(score: Score, *, sign: bool = False) -> str:
    """The value, and its interval when there is one."""
    text = signed if sign else percent
    if score.low is None or score.high is None:
        return text(score.value)
    return f"{text(score.value)} ({text(score.low)} to {text(score.high)})"


@dataclass(frozen=True, slots=True)
class Page:
    results: Results
    plan: Plan
    label: str
    commit: str
    revision: str
    gates: GateSettings
    settings: JudgeSettings
    recovery: RecoverySettings
    bootstrap: StoreBootstrap

    @property
    def days(self) -> str:
        return f"Days {self.plan.span.first} to {self.plan.span.last}"


def headline(scored: Mapping[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """The days with no flag in all 24 hours, whose truth is known. See decision 0012."""
    return {method: days.filter("never_flagged") for method, days in scored.items()}


def score_lines(page: Page, scored: Mapping[str, pl.DataFrame], label: str) -> Iterator[list[str]]:
    for method, days in scored.items():
        yield [
            label,
            method.upper(),
            f"{days.height:,}",
            with_interval(page.bootstrap.score(days, WAPE)),
            with_interval(page.bootstrap.score(days, WPE), sign=True),
            with_interval(page.bootstrap.score(days, COVERAGE)),
        ]


def overall_table(page: Page, scored: Mapping[str, pl.DataFrame]) -> str:
    without = {method: days.filter(NOT_ZERO) for method, days in scored.items()}
    return markdown_table(
        ["Days", "Method", "Hidden days", "WAPE", "WPE", "Coverage of the 80% interval"],
        [
            *score_lines(page, scored, "all"),
            *score_lines(page, without, "without discount 0"),
        ],
        text_columns=2,
    )


def group_table(
    page: Page, scored: Mapping[str, pl.DataFrame], name: str, groups: Mapping[str, pl.Expr]
) -> str:
    """One line per group and method. The last two columns leave out rows with discount 0."""

    def lines() -> Iterator[list[str]]:
        for label, group in groups.items():
            part = {method: days.filter(group) for method, days in scored.items()}
            for line, days in zip(score_lines(page, part, label), part.values(), strict=True):
                without = days.filter(NOT_ZERO)
                if days.height:
                    truth = amount(days.select(pl.col("truth").mean()).item())
                    extra = [percent(measure(without, WAPE)), signed(measure(without, WPE))]
                    yield [*line[:3], truth, *line[3:], *extra]

    headers = [name, "Method", "Hidden days", "Average true sales", "WAPE", "WPE", "Coverage"]
    return markdown_table(
        [*headers, "WAPE without discount 0", "WPE without discount 0"], lines(), text_columns=2
    )


def hour_groups(ends: Sequence[int]) -> dict[str, pl.Expr]:
    starts = [1, *(end + 1 for end in ends)]
    return {
        f"{start} to {end}": pl.col("hidden_hours").is_between(start, end)
        for start, end in zip(starts, ends, strict=False)
    }


def breakdowns(page: Page, protocol: str) -> Iterator[str]:
    scored = headline(page.results.scored[protocol])
    categories = scored["r0"][CATEGORY].unique().sort()
    groupings = {
        "By demand tier": ("Tier", {name: pl.col("tier") == name for name in TIERS}),
        "By hours hidden": ("Hours hidden", hour_groups(page.settings.hours_hidden_groups)),
        "By first-level category": (
            "Category",
            {f"category {code}": pl.col(CATEGORY) == code for code in categories},
        ),
    }
    for title, (name, groups) in groupings.items():
        if protocol == FULL_DAYS and name == "Hours hidden":
            continue
        yield f"### {title}: {protocol} hiding"
        yield f"{page.days}, no flag in all 24 hours."
        yield group_table(page, scored, name, groups)


def difference_lines(page: Page) -> Iterator[list[str]]:
    for protocol, scored in page.results.scored.items():
        days = headline(scored)
        for one, other in COMPARED:
            found = page.bootstrap.difference(days[one], days[other], WAPE)
            points = [
                "none" if value is None else f"{value * 100:+.1f}"
                for value in (found.value, found.low, found.high)
            ]
            pair = f"{one.upper()} minus {other.upper()}"
            yield [protocol, pair, points[0], f"{points[1]} to {points[2]}"]


def count_lines(page: Page) -> Iterator[list[str]]:
    for protocol, everything in page.results.truth.items():
        days = everything.filter("never_flagged")
        no_stock, touched = ~pl.col("can_hide"), pl.col("touched")
        scored = pl.col("hidden_hours") > 0
        counts = days.select(
            days=pl.len(),
            no_stock=no_stock.sum(),
            lasted=(pl.col("can_hide") & ~touched).sum(),
            no_flag=(touched & ~scored).sum(),
            scored=scored.sum(),
        ).row(0)
        yield [protocol, *(f"{count:,}" for count in counts), percent(counts[-1] / counts[0])]


def head(page: Page) -> Iterator[str]:
    yield f"# Demand recovery: scores on the {page.label} days"
    yield (
        "Written by `make judge-recovery`. **Do not edit this file by hand**: change the code and "
        "run it again."
    )
    cutoffs = ", ".join(map(str, page.plan.cutoffs))
    use = (
        "These days are for making choices, so nothing here is a final result."
        if page.label == "tuning"
        else "These days are for judging, and every run is listed in `docs/judging-log.md`."
    )
    exposures = ", ".join(
        f"{exposure:g} in {method.upper()}"
        for method, exposure in page.recovery.last_hour_exposure.items()
    )
    yield (
        f"- **{page.days}.** {use}\n"
        "- **Truth**: total sales of days with no flag in all 24 hours, unless a table says "
        "otherwise (`docs/decisions/0012-how-recovery-is-judged.md`).\n"
        f"- **Causal**: recovery ran with the cutoffs {cutoffs}. A day is scored from the run of "
        "its week, which saw nothing later than its cutoff.\n"
        f"- **Intervals** hold the middle {page.bootstrap.confidence:.0%} of "
        f"{len(page.bootstrap.times):,} resamples of whole stores. A group with fewer than "
        f"{page.bootstrap.minimum_stores} stores gets none.\n"
        "- **WPE** above 0 means that recovered demand is too high. Coverage is for methods that "
        "give an interval. R0, R1 and R3 give none.\n"
        f"- The hour before a stockout counts for {exposures}. Each method has its own "
        "value, picked on the tuning days by the same rule (`docs/recovery-choices.md` and "
        "`docs/recovery-choices-r3.md`).\n"
        f"- Dataset revision `{page.revision}`, code at commit `{page.commit}`."
    )


def bias_section(page: Page) -> Iterator[str]:
    results = page.results
    scored, partly = results.by_stock["sales"][0], results.by_stock["sales"][2]
    yield "## In-stock days lean towards low demand"
    yield (
        "Every score here comes from days that were really in stock. Busy days run out more, so "
        "these are quieter days than the ones that recovery is needed for. The table shows "
        "recorded sales. On days with a stockout, true demand is higher than that."
    )
    yield markdown_table(
        [f"Real stock, {page.days.lower()}", "Days", "Share", "Average recorded sales"],
        (
            [name, f"{days:,}", percent(share), amount(sales, 3)]
            for name, days, share, sales in results.by_stock.iter_rows()
        ),
    )
    yield (
        f"Days that ran out for part of the day sold {signed(partly / scored - 1)} compared with "
        "the scored days, even though some of their demand is missing."
    )


def realism_section(page: Page) -> Iterator[str]:
    results = page.results
    yield "## Are the pretend run-outs realistic?"
    yield (
        f"{page.days}. A run-out day is in stock at hour 6 and first flagged in hours 7 to 21. "
        "Real: all days. Pretend: days with no flag in all 24 hours. The factor of the pretend "
        f"stock was fitted on days {page.settings.fit.days.first} to {page.settings.fit.days.last} "
        "only (`docs/decisions/0013-pretend-stock.md`)."
    )
    yield run_out_table(results.real, results.pretend)
    gap, limit = results.real.gap(results.pretend), page.settings.fit.largest_gap
    yield (
        f"The limit is {limit * 100:g} points, so the curves are "
        f"{'close enough' if gap <= limit else '**too far apart**'}."
    )
    yield "### Busy days are hidden more often"
    yield (
        f'{page.days}, days with no flag in all 24 hours and a pretend stock. "Busy" is the day\'s '
        "true sales divided by the average of the same series, so 1 is an ordinary day."
    )
    yield markdown_table(
        ["Pretend stock", "Days", "Average true sales", "Average busy"],
        (
            ["ran out" if ran_out else "lasted", f"{days:,}", amount(truth, 3), amount(busy)]
            for ran_out, days, truth, busy in results.by_outcome.iter_rows()
        ),
    )
    yield markdown_table(
        ["Days of the series", "Days", "Average busy", "Average true sales", "Ran out"],
        (
            [third, f"{days:,}", amount(busy), amount(truth, 3), percent(ran_out)]
            for third, days, busy, truth, ran_out in results.by_busy.iter_rows()
        ),
    )


def counts_section(page: Page) -> Iterator[str]:
    yield "## Which days are scored"
    yield (
        f"{page.days}, no flag in all 24 hours. A day gets no pretend stock when its product is "
        "sold in no other store, or when its store has no other product to measure it by. A "
        "run-out in hour 23 leaves no flag, so no method can know about it."
    )
    yield markdown_table(
        [
            "Hiding", "Days", "No pretend stock", "Nothing hidden", "Ran out, no flag", "Scored",
            "Share scored",
        ],
        count_lines(page),
    )  # fmt: skip
    out = page.results.by_stock["share"][2] + page.results.by_stock["share"][3]
    yield f"In real life, {percent(out)} of all these days have a stockout in hours 6 to 21."


def second_truth_section(page: Page) -> Iterator[str]:
    yield "## How much the choice of truth matters"
    yield (
        f"{page.days}, with **no flag in hours 6 to 21**. Night flags are allowed, so some night "
        "sales may be missing from the truth. Same runs as above. Nothing is chosen by this table."
    )
    lines = [
        line
        for protocol, scored in page.results.scored.items()
        for line in score_lines(page, scored, protocol)
    ]
    yield markdown_table(
        ["Hiding", "Method", "Hidden days", "WAPE", "WPE", "Coverage of the 80% interval"],
        lines,
        text_columns=2,
    )


def render(page: Page) -> str:
    def sections() -> Iterator[str]:
        yield from head(page)
        for protocol, scored in page.results.scored.items():
            yield f"## {TITLES[protocol]}"
            if protocol == RANDOM:
                yield (
                    "A second table only: these masks never look at sales, so they say nothing "
                    "about busy days. They also hide another part of the day than real run-outs "
                    "do. The WAPE of R0 is the share of sales that was hidden, so compare that "
                    "first: where more is hidden, every method looks worse. "
                    "**The published scores of the dataset paper (TimesNet, "
                    "27.62% WAPE and 1.43% WPE) are not comparable with these**, because their "
                    "models also see later days and are scored on all 90 days, and the paper does "
                    "not state its missing rate. All differences are in "
                    "`docs/decisions/0014-random-hiding.md`."
                )
            if protocol == FULL_DAYS:
                yield (
                    f"{percent(page.settings.full_days.share)} of the in-stock days, chosen at "
                    "random, lose all 24 hours. Real ones are not random, and often last for days. "
                    "This is reported on its own, and never mixed with the other tables."
                )
            yield f"{page.days}, no flag in all 24 hours."
            yield overall_table(page, headline(scored))
        yield "## The methods against each other"
        yield (
            f"{page.days}, no flag in all 24 hours. The WAPE of one method minus that of another, "
            "in percentage points, on the same resampled stores. Below 0 means that the first one "
            "is better."
        )
        yield markdown_table(
            ["Hiding", "Methods", "Difference", "Interval"], difference_lines(page), text_columns=2
        )
        where = (
            "judged in `docs/gates/G2.md`"
            if page.label == JUDGING
            else "not judged here: it needs the judging days"
        )
        yield f"Gate G2 is {where}. Its rule: {page.gates.g2.rule}"
        yield from bias_section(page)
        yield from realism_section(page)
        yield from counts_section(page)
        yield from second_truth_section(page)
        yield "## Details"
        for protocol in page.results.scored:
            yield from breakdowns(page, protocol)

    return "\n\n".join(sections()) + "\n"
