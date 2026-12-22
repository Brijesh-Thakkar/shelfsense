"""Write the data profile as Markdown. Every number in it comes from the measured `Profile`."""

from collections.abc import Iterable, Iterator, Mapping, Sequence

import polars as pl

from shelfsense_pipeline.dataset.manifest import Manifest
from shelfsense_pipeline.profile.check import CheckedFact
from shelfsense_pipeline.profile.hours import STOCK_HOURS
from shelfsense_pipeline.profile.measure import Profile
from shelfsense_pipeline.profile.settings import ProfileSettings, Published
from shelfsense_pipeline.profile.zero_discount import ZeroDiscount


def percent(share: float | None, decimals: int = 1) -> str:
    return "none" if share is None else f"{share * 100:.{decimals}f}%"


def amount(value: float | None, decimals: int = 2) -> str:
    return "none" if value is None else f"{value:,.{decimals}f}"


def markdown_table(
    headers: Sequence[str], lines: Iterable[Sequence[object]], text_columns: int = 1
) -> str:
    """The first columns are text, and the others are aligned to the right."""
    rule = [*["---"] * text_columns, *["---:"] * (len(headers) - text_columns)]
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in [headers, rule, *lines])


def measured(value: float, published: Published) -> str:
    """More decimals than were published, so the rounding can be checked by eye."""
    if published.unit == "%":
        return percent(value, 3)
    return amount(value, 0 if value == int(value) else 3)


def fact_lines(facts: Mapping[str, CheckedFact]) -> Iterator[Sequence[str]]:
    """One line per reading. A reading that does not match is shown as well."""
    for fact in facts.values():
        several = len(fact.readings) > 1
        for how, value in fact.readings.items():
            result = "pass" if fact.passed else "FAIL"
            if several and fact.passed and how not in fact.matching:
                result = "does not match"
            yield fact.label, how, str(fact.published), measured(value, fact.published), result


def facts_table(facts: Mapping[str, CheckedFact]) -> str:
    headers = ["Fact", "How it was counted", "Published", "Measured", "Result"]
    return markdown_table(headers, fact_lines(facts), text_columns=2)


def several_readings(facts: Mapping[str, CheckedFact]) -> Iterator[str]:
    for fact in facts.values():
        if len(fact.readings) > 1:
            found = ", ".join(fact.matching) or "none of them"
            yield (
                f'"{fact.label}" can be read in {len(fact.readings)} ways, and all are shown. '
                f"The one that matches is: {found}. "
                "See `docs/decisions/0006-readings-of-a-published-fact.md`."
            )


def flag_section(profile: Profile, settings: ProfileSettings) -> Iterator[str]:
    table = profile.flag_table.with_columns(ratio=pl.col("out_mean") / pl.col("in_mean"))
    stock_hours = pl.col("hour").is_in(list(STOCK_HOURS))
    day: list[float] = table.filter(stock_hours)["ratio"].to_list()
    night: list[float] = table.filter(~stock_hours)["ratio"].to_list()
    outside = profile.outside
    yield "## What the stock flag means (DATA-3)"
    yield (
        "Mean sales in one hour, for rows with flag 1 and flag 0 at that same hour. The rule, set "
        "before measuring: flag 1 must be lower in every hour with at least "
        f"{settings.flag_check_min_rows:,} rows of each flag. "
        f"Result: **{'pass' if profile.flag_check_passed else 'FAIL'}**."
    )
    yield markdown_table(
        ["Hour", "Rows, flag 1", "Rows, flag 0", "Mean, flag 1", "Mean, flag 0", "Ratio"],
        (
            (
                row["hour"],
                f"{row['out_rows']:,}",
                f"{row['in_rows']:,}",
                amount(row["out_mean"], 5),
                amount(row["in_mean"], 5),
                amount(row["ratio"]),
            )
            for row in table.to_dicts()
        ),
    )
    yield (
        "So 1 means **out of stock**, and the code holds this once, as `OUT_OF_STOCK`. The gap is "
        f"large in hours 6 to 21, where flagged hours sell {percent(min(day), 0)} to "
        f"{percent(max(day), 0)} of what the others do. It is smaller at night (hours 0 to 5, 22 "
        f"and 23), at {percent(min(night), 0)} to {percent(max(night), 0)}, where sales are tiny."
    )
    flags_here, flagged_here = (
        outside["share_of_flagged_hours"],
        outside["flagged_share_of_these_hours"],
    )
    yield markdown_table(
        ["Hours 0 to 5, 22 and 23", "Share"],
        [
            ("Share of all sales made in these hours", percent(outside["share_of_sales"])),
            (
                "Share of all flagged hours that fall here",
                percent(flags_here),
            ),
            (
                "Share of these hours that are flagged",
                percent(flagged_here),
            ),
        ],
    )
    yield (
        "Stock analysis uses hours 6 to 21, as the official code does. Recovery (M2) must decide "
        "how to treat the other hours: they hold few sales but many flags."
    )


def run_out_section(profile: Profile) -> Iterator[str]:
    found = profile.run_out
    yield "## How items run out (DATA-4)"
    yield (
        "A run-out day is in stock at hour 6 and has a first flagged hour from 7 to 21. We look at "
        "that hour and at the hour just before it. Later returns of stock are ignored."
    )
    yield markdown_table(
        ["Run-out days", "Value"],
        [
            ("Number of days", f"{found.days:,}"),
            ("First flagged hour has a sale", percent(found.first_flagged_hour_with_a_sale)),
            ("Hour before it has a sale", percent(found.hour_before_with_a_sale)),
        ],
    )
    yield (
        "The item runs out during the last unflagged hour, so that hour is only partly observed. "
        "REC-3 chooses how much of it to count as exposure (0.5, 0.75 or 1)."
    )


def stockout_lines(table: pl.DataFrame, name: str) -> Iterator[Sequence[str]]:
    for key, rows, hours, some, whole in table.iter_rows():
        yield f"{name} {key}", f"{rows:,}", percent(hours), percent(some), percent(whole)


def stockout_sections(profile: Profile) -> Iterator[str]:
    hours = profile.by_hour
    yield "## Stockout rate by hour"
    yield markdown_table(
        ["Hour", "Out of stock"], ((hour, percent(share)) for hour, share in hours.iter_rows())
    )
    counted = hours.filter(pl.col("hour").is_in(list(STOCK_HOURS))).sort("out")
    low, high = counted.row(0), counted.row(-1)
    yield (
        f"Within hours 6 to 21 the rate goes from {percent(low[1])} at hour {low[0]} to "
        f"{percent(high[1])} at hour {high[0]}. Demand late in the day is hidden most often, so "
        "the usual share of a day in each hour must be learned from hours that were in stock."
    )
    headers = ["Rows", "Hours out", "Days with a stockout", "Days out all day"]
    for title, name, table in (
        ("city", "city", profile.by_city),
        ("first-level category", "category", profile.by_category),
    ):
        yield f"## Stockout rate by {title}"
        yield markdown_table([title.capitalize(), *headers], stockout_lines(table, name))
        rate = table.sort("hours_out")
        yield (
            f"The share of hours out goes from {percent(rate['hours_out'][0])} ({name} "
            f"{rate.item(0, 0)}, {rate['rows'][0]:,} rows) to {percent(rate['hours_out'][-1])} "
            f"({name} {rate.item(-1, 0)}, {rate['rows'][-1]:,} rows). "
            "The numbers are anonymous codes, so no names are given."
        )


def state_section(profile: Profile) -> Iterator[str]:
    states = {row["state"]: row for row in profile.states.to_dicts()}
    out, full = states["out all day"], states["in stock all day"]
    yield "## Full-day stockouts and zero sales"
    yield markdown_table(
        ["Stock in hours 6 to 21", "Share of days", "Days with zero sales", "Average daily sales"],
        (
            (name, percent(row["share"]), percent(row["zero_sales"]), amount(row["mean_sales"], 3))
            for name, row in states.items()
        ),
    )
    yield (
        f"Full-day stockouts are {percent(out['share'])} of days, and "
        f"{percent(profile.series_ever_out_all_day)} of series have at least one. They hold almost "
        "no information about demand, so recovery must rely on past days there. When an item is in "
        f"stock all day, only {percent(full['zero_sales'])} of days have zero sales, so a zero is "
        "usually a sign of missing stock and not of missing demand."
    )


def step_section(profile: Profile) -> Iterator[str]:
    yield "## Smallest sales step"
    yield markdown_table(
        ["Step", "Daily sales above 0", "Hourly sales above 0"],
        (
            (f"{step:g}", percent(daily, 2), percent(hourly, 2))
            for step, daily, hourly in profile.steps.iter_rows()
        ),
    )
    yield (
        f"The smallest sale is {amount(profile.smallest['hourly'])} in an hour and "
        f"{amount(profile.smallest['daily'])} in a day. Sales move mostly in steps of 0.1 and are "
        "not whole units, so models must not assume counts, and order quantities need their own "
        "rounding rule."
    )


def tier_section(profile: Profile) -> Iterator[str]:
    cuts, tiers = profile.cuts, profile.tiers
    ranges = {
        "low": f"up to {cuts.low_max:g}",
        "medium": f"above {cuts.low_max:g}, up to {cuts.medium_max:g}",
        "high": f"above {cuts.medium_max:g}",
    }
    yield "## Demand tiers"
    yield (
        f"Thirds of the series by average daily sales on fully in-stock days, from days "
        f"{cuts.first_day} to {cuts.last_day} only. All columns use these days."
    )
    yield markdown_table(
        ["Tier", "Average daily sales", "Series", "Mean", "Hours out", "Days with zero sales"],
        (
            (
                row["tier"],
                ranges[row["tier"]],
                f"{row['series']:,}",
                amount(row["mean_level"]),
                percent(row["hours_out"]),
                percent(row["zero_sales"]),
            )
            for row in tiers.to_dicts()
        ),
    )
    yield (
        f"{tiers['used_all_days'].sum():,} series had no fully in-stock day and used all their "
        "days instead, so their level may be too low. The cut points are saved in "
        "`config/tiers.yaml`. These days come before every validation fold, "
        "so the tiers cannot leak."
    )


def price_section(profile: Profile) -> Iterator[str]:
    bands, habits = profile.price_bands, profile.price_habits
    invalid = bands.row(0, named=True)
    full = bands.row(-2, named=True)
    yield "## Price-off patterns"
    yield (
        "`discount` is the share of the price that the customer pays. Average sales use fully "
        "in-stock days only."
    )
    yield markdown_table(
        ["Discount", "Rows", "Share", "activity_flag 1", "Hours out", "Average daily sales"],
        (
            (
                row["discount"],
                f"{row['rows']:,}",
                percent(row["share"], 2),
                percent(row["activity"]),
                percent(row["hours_out"]),
                amount(row["in_stock_sales"]),
            )
            for row in bands.to_dicts()
        ),
    )
    yield markdown_table(
        ["Price cut: discount above 0 and below 1", "Share"],
        [
            ("Days with a price cut", percent(habits["days_with_a_price_cut"])),
            ("Series never cut", percent(habits["series_never_cut"])),
            ("Series cut every day", percent(habits["series_always_cut"])),
            ("Cut days followed by another cut day", percent(habits["still_cut_the_next_day"])),
        ],
    )
    yield (
        "Price cuts are common and last for days, so expected demand must know the price. The "
        "bands hold different products, so this table does not show what a cut causes. Rows with "
        f"discount 0 sell {amount(invalid['in_stock_sales'])} a day on average against "
        f"{amount(full['in_stock_sales'])} at full price. They are not ordinary rows with a "
        "missing price, so the flag that marks them matters."
    )


def zero_discount_section(zero: ZeroDiscount, settings: ProfileSettings) -> Iterator[str]:
    extent, runs, spread = zero.extent, zero.runs, zero.spread
    widespread = percent(settings.widespread_share, 0)
    yield "## Discount 0 rows"
    yield (
        "A price of 0 is not possible, so these rows need care. This section only reports on them: "
        "how they are cleaned has not changed."
    )
    yield markdown_table(
        ["Rows with discount 0", "Value"],
        [
            ("Rows", f"{extent['rows']:,}"),
            *(
                (name.capitalize(), f"{extent[name]:,}")
                for name in ("series", "products", "stores")
            ),
            ("First-level categories", f"{extent['categories']:,}"),
            ("Share of all rows", percent(extent["share_of_rows"], 2)),
            ("Share of all sales", percent(extent["share_of_sales"], 2)),
        ],
    )
    yield (
        "**Are the products different, or the days?** Daily sales on fully in-stock days. The two "
        "middle lines hold the same series, those with both kinds of in-stock day."
    )
    yield markdown_table(
        ["In-stock days", "Days", "Series", "Mean", "Median", "90th percentile"],
        (
            (name, f"{rows:,}", f"{series:,}", amount(mean), amount(median), amount(p90))
            for name, rows, series, mean, median, p90 in zero.levels.iter_rows()
        ),
    )
    yield (
        "In the median series of the middle lines, the mean on discount-0 days is "
        f"{amount(zero.ratio, 1)} times the mean on its other days."
    )
    yield "**How long does it last?** A run is a row of consecutive discount-0 days of one series."
    yield markdown_table(
        ["Runs", "Value"],
        [
            ("Number of runs", f"{runs['runs']:,}"),
            ("Runs of a single day", percent(runs["one_day"])),
            ("Mean length in days", amount(runs["mean"], 1)),
            ("Median length in days", amount(runs["median"], 1)),
            ("90th percentile in days", amount(runs["p90"], 1)),
            ("Longest in days", runs["longest"]),
            ("Runs that touch the first or last day, so may be longer", runs["at_an_edge"]),
            ("Runs that fill the whole period", runs["whole_period"]),
        ],
    )
    yield (
        "**Do stores share it?** For each product and day with at least one discount 0, the share "
        "of the stores selling that product that show 0. "
        f"{spread['in_one_store_only']:,} product-days had one store only, and are left out of "
        "the shares."
    )
    yield markdown_table(
        ["Product-days with a discount 0", "Value"],
        [
            ("Number of product-days", f"{spread['product_days']:,}"),
            ("Mean share of stores", percent(spread["mean"])),
            ("Median share of stores", percent(spread["median"])),
            ("Every store shows 0", percent(spread["every_store"])),
            (f"At least {widespread} of stores show 0", percent(spread["widespread"])),
            ("Exactly one store shows 0", percent(spread["one_store_shows_zero"])),
        ],
    )
    yield "**Activity and stockouts**, in hours 6 to 21."
    yield markdown_table(
        ["Rows", "activity_flag 1", "Days with a stockout", "Hours out"],
        (
            (
                "discount 0" if is_zero else "all other rows",
                percent(activity),
                percent(days),
                percent(hours),
            )
            for is_zero, activity, days, hours in zero.flags.iter_rows()
        ),
    )
    yield from zero_discount_conclusions(zero)


def zero_discount_conclusions(zero: ZeroDiscount) -> Iterator[str]:
    """Written for the pinned data. Read them again if the dataset revision ever changes."""
    same, other = zero.levels.row(1, named=True), zero.levels.row(2, named=True)
    everyone = zero.levels.row(0, named=True)
    yield "**What the numbers support**"
    yield "\n".join(
        [
            f"- Mostly the products are different. Only {zero.extent['products']} products are "
            f"involved, and {everyone['rows'] - same['rows']:,} of the {everyone['rows']:,} "
            "in-stock discount-0 days belong to series with no other in-stock day to compare.",
            f"- The days differ too, in the {same['series']} series that can be compared, but this "
            f"rests on {same['rows']} discount-0 days against {other['rows']:,} others.",
            "- The value is usually shared by most stores that sell the product, and often lasts "
            "for weeks. That fits something set for a product as a whole better than scattered "
            "typing mistakes.",
            "- `activity_flag` is almost never 1 on these rows, so they do not look like the other "
            "promotions in the data.",
        ]
    )
    yield "**What they cannot show**"
    yield "\n".join(
        [
            "- Why the discount is 0. The files do not say, and several causes fit.",
            "- When the value was recorded. The files hold no such time. A value filled in later "
            "from the head office would also be shared by all stores.",
            "- That discount 0 raises sales. The products, the dates and the demand trend differ.",
        ]
    )
    yield (
        "**Known in advance? The evidence does not support treating discount 0 as known in "
        "advance.** Shared, long runs are consistent with a plan, but they do not prove one, and "
        "nothing here shows that the value existed before the sale. The PRD assumes that discounts "
        "are planned. If this value was recorded after the sale, using it for a future day would "
        "leak the future. Its value on days up to `as_of` is safe only if it was recorded by then, "
        "which the files cannot confirm either."
    )


def difference_section(profile: Profile) -> Iterator[str]:
    yield "## Where the synthetic data differs most"
    yield markdown_table(
        ["Measure", "Real", "Synthetic"],
        (
            (item.label, amount(item.real, 3), amount(item.synthetic, 3))
            for item in profile.differences
        ),
    )
    yield (
        "The largest differences by ratio, among shares (0 to 1) and averages. The synthetic data "
        "is only for tests, so nothing learned from it about these measures holds for the "
        "real data. This is a report: the generator was not changed."
    )


def render(profile: Profile, manifest: Manifest, settings: ProfileSettings, days: int) -> str:
    """The whole file. The same data and settings always give the same text."""
    parts = [
        "# Data profile",
        "Written by `make profile`. **Do not edit this file by hand**: change the code and run it "
        "again.",
        f"Data: [{manifest.source.rsplit('/', 1)[-1]}]({manifest.source}), {manifest.license}, "
        f"revision `{manifest.revision}`, file `train` with {manifest.files['train'].rows:,} rows "
        f"over {days} days. The test week (`eval`, days 91 to 97) was not read.",
        "The data covers 97 days, so it says nothing about yearly seasons.",
        "## Published facts",
        "Published values come from PRD section 3 and are stored in `config/profile.yaml`. A fact "
        "passes when the measured number rounds to the published one. For facts published as "
        '"about", the accepted range is shown.',
        facts_table(profile.facts),
        *several_readings(profile.facts),
        *flag_section(profile, settings),
        *run_out_section(profile),
        *stockout_sections(profile),
        *state_section(profile),
        *step_section(profile),
        *tier_section(profile),
        *price_section(profile),
        *zero_discount_section(profile.zero_discount, settings),
        *difference_section(profile),
    ]
    return "\n\n".join(parts) + "\n"
