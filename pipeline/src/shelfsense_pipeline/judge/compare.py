"""Do pretend run-outs look like the real ones? Two checks, both without any method's score."""

import numpy as np

from shelfsense_pipeline.judge.days import Days
from shelfsense_pipeline.judge.fit import RUN_OUT_HOURS, RunOuts, count_run_outs
from shelfsense_pipeline.judge.run_out import run_out
from shelfsense_pipeline.profile.report import markdown_table, percent
from shelfsense_pipeline.recovery.history import Floats


def compare_run_outs(days: Days, stock: Floats) -> tuple[RunOuts, RunOuts]:
    """The real run-outs of all days, and the pretend ones of the days with a known truth."""
    judged = days.never_flagged & np.isfinite(stock)
    pretend = run_out(days.sales[judged], stock[judged])
    return count_run_outs(days.flagged), count_run_outs(pretend.gone)


def run_out_table(real: RunOuts, pretend: RunOuts) -> str:
    """Cumulative shares by the hour of the first flag, and how often stock runs out."""
    lines = [
        (hour, percent(one), percent(other), f"{(other - one) * 100:+.1f}")
        for hour, one, other in zip(RUN_OUT_HOURS, real.by_hour, pretend.by_hour, strict=True)
    ]
    rates = ("Days that run out", percent(real.rate), percent(pretend.rate))
    table = markdown_table(
        ["First flag at or before hour", "Real", "Pretend", "Gap, points"],
        [*lines, (*rates, f"{(pretend.rate - real.rate) * 100:+.1f}")],
    )
    return f"{table}\n\nLargest gap between the curves: {real.gap(pretend) * 100:.1f} points."
