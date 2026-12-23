"""Try every allowed choice of a method on the tuning days, with the realistic test only.

R1 gets the same care as R2, so that R2 has a fair opponent. All choices see the same hidden copy,
and one k or one per tier share the same expected demand. R3 is tried on its own, by the same rule.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date

import polars as pl

from shelfsense_pipeline.features.panel import KEY
from shelfsense_pipeline.recovery.gamma_poisson import Fitted, estimate, fit, learn_belief
from shelfsense_pipeline.recovery.history import read_history
from shelfsense_pipeline.recovery.hourly import expect_hidden_sales, fill
from shelfsense_pipeline.recovery.method import Estimate, Evidence, to_table
from shelfsense_pipeline.recovery.recover import weigh
from shelfsense_pipeline.recovery.scaling import scale_up
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.recovery.spread import by_level


@dataclass(frozen=True, slots=True)
class Option:
    """One set of choices. Only R2 has `trust_by_tier`, and only R3 has a Tweedie `power`."""

    method: str
    exposure: float
    trust_by_tier: bool | None = None
    power: float | None = None

    @property
    def k(self) -> str:
        return {None: "none", False: "one for all", True: "one per tier"}[self.trust_by_tier]


@dataclass(frozen=True, slots=True)
class Tried:
    """The answers of every option by day, and what R2 learned at the last cutoff.

    `expected` holds the expected demand of each day by exposure. `fitted` is by option.
    """

    answers: Mapping[Option, pl.DataFrame]
    expected: Mapping[float, pl.DataFrame]
    fitted: Mapping[Option, Fitted]
    last_sales: pl.Series


@dataclass(frozen=True, slots=True)
class Value:
    """The two numbers that a choice is made by."""

    wape: float
    wpe: float


def try_one_exposure(
    evidence: Evidence, exposure: float, settings: RecoverySettings
) -> Iterator[tuple[Option, Estimate, Fitted | None]]:
    yield Option("r1", exposure), scale_up(evidence, settings), None
    belief = learn_belief(evidence, settings)
    for by_tier in (False, True):
        fitted = fit(evidence, belief, settings, trust_by_tier=by_tier)
        yield Option("r2", exposure, by_tier), estimate(evidence, fitted, settings), fitted


def try_options(rows: pl.LazyFrame, cutoffs: Sequence[date], settings: RecoverySettings) -> Tried:
    """`rows` are those of a hidden copy. Each day comes from the first run that may see it."""
    # No score uses the draws, so one is enough.
    settings = replace(settings, seeds=settings.seeds[:1])
    answers: dict[Option, list[pl.DataFrame]] = {}
    expected: dict[float, list[pl.DataFrame]] = {}
    fitted_last: dict[Option, Fitted] = {}
    last_sales = pl.Series(dtype=pl.Float64)
    done = date.min
    for cutoff in cutoffs:
        history = read_history(rows, cutoff)
        new = pl.col("dt") > done
        for exposure in settings.allowed_last_hour_exposures:
            evidence = weigh(history, settings, exposure)
            for option, found, fitted in try_one_exposure(evidence, exposure, settings):
                table = to_table(evidence, found).filter(new)
                answers.setdefault(option, []).append(
                    table.select(*KEY, "recovered", "lower", "upper")
                )
                if fitted is None:
                    continue
                fitted_last[option] = fitted
                if not option.trust_by_tier:
                    mean = pl.Series(fitted.belief.expected.mean)
                    expected.setdefault(exposure, []).append(
                        history.days.select(*KEY, expected=mean).filter(new)
                    )
        done = cutoff
        last_sales = history.days["sale_amount"]
    return Tried(
        answers={option: pl.concat(parts) for option, parts in answers.items()},
        expected={exposure: pl.concat(parts) for exposure, parts in expected.items()},
        fitted=fitted_last,
        last_sales=last_sales,
    )


def try_hourly(
    rows: pl.LazyFrame, cutoffs: Sequence[date], settings: RecoverySettings
) -> dict[Option, pl.DataFrame]:
    """The answers of R3 by option. The models of one power serve every exposure."""
    answers: dict[Option, list[pl.DataFrame]] = {}
    done = date.min
    for cutoff in cutoffs:
        history = read_history(rows, cutoff)
        weighed = {
            exposure: weigh(history, settings, exposure)
            for exposure in settings.allowed_last_hour_exposures
        }
        for power in settings.r3.allowed_tweedie_powers:
            changed = replace(settings, r3=replace(settings.r3, tweedie_power=power))
            # Any of them will do, because the models do not depend on the exposure of R3.
            hidden = expect_hidden_sales(next(iter(weighed.values())), changed)
            for exposure, evidence in weighed.items():
                table = to_table(evidence, fill(evidence, hidden, exposure, changed))
                answers.setdefault(Option("r3", exposure, power=power), []).append(
                    table.filter(pl.col("dt") > done).select(*KEY, "recovered", "lower", "upper")
                )
        done = cutoff
    return {option: pl.concat(parts) for option, parts in answers.items()}


def pick[Choice](values: Mapping[Choice, Value], tolerance: float) -> Choice:
    """The lowest WAPE. Of all within `tolerance` of it, the one with the WPE closest to 0."""
    best = min(value.wape for value in values.values())
    close = [option for option, value in values.items() if value.wape - best <= tolerance]
    return min(close, key=lambda option: abs(values[option].wpe))


def bias_table(truth: pl.DataFrame, expected: pl.DataFrame) -> pl.DataFrame:
    """Expected demand against true sales, on all days with no flag and on parts of them.

    The hidden days are busier than usual, so expected demand should be too low on them. Only the
    first line can show a bias of the model.
    """
    days = truth.filter("never_flagged").join(expected, on=KEY, how="left", validate="1:1")
    hidden = pl.col("hidden_hours") > 0
    groups = {
        "all days with no flag": pl.lit(True),
        "hidden by the judge": hidden,
        "not hidden": ~hidden,
        **{f"{tier} demand": pl.col("tier") == tier for tier in ("low", "medium", "high")},
    }
    return pl.concat(
        days.filter(group).select(
            group=pl.lit(name),
            days=pl.len(),
            truth=pl.col("truth").mean(),
            expected=pl.col("expected").mean(),
            bias=pl.col("expected").sum() / pl.col("truth").sum() - 1,
        )
        for name, group in groups.items()
    )


def spread_table(fitted: Fitted, sales: pl.Series, groups: int) -> pl.DataFrame:
    """Real against modelled variance, on the days that taught it."""
    teaching = fitted.belief.teaching
    expected = fitted.belief.expected.mean[teaching]
    table = by_level(sales.to_numpy()[teaching], expected, groups)
    modelled = pl.Series(fitted.spread.variance(table["expected"].to_numpy()))
    return table.select("expected", "days", real="variance", modelled=modelled)
