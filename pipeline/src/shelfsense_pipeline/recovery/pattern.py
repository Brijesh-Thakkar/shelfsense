"""The hourly pattern: the usual share of a day's demand in each hour. See decision 0011."""

from dataclasses import dataclass

import numpy as np

from shelfsense_pipeline.recovery.groups import Groups
from shelfsense_pipeline.recovery.history import Floats, History, Ints
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.schema import COUNTED_HOURS, HOURS_PER_DAY


@dataclass(frozen=True, slots=True)
class Pattern:
    """Shares by hour, on the last axis. Each line is at least 0 and adds up to 1.

    `by_day_type` pools all stores: its axes are category and kind of day. `by_group` has one line
    per number in `Groups.of_day`. `days` counts the days behind each group.
    """

    by_day_type: Floats
    by_group: Floats
    days: Ints


def lean(summed: Floats, days: Ints, parent: Floats, lean_days: float) -> Floats:
    """The average of a group's days, mixed with `lean_days` days that look like the parent.

    A group with no days gets its parent's shares, and one with many days keeps its own.
    """
    mixed: Floats = (summed + lean_days * parent) / (days[..., None] + lean_days)
    return mixed


def learn_pattern(history: History, groups: Groups, settings: RecoverySettings) -> Pattern:
    """Learn from days with no flag in hours 6 to 21, and with sales. Every such day counts once.

    A day that ran out would hide its evening and bend the pattern towards the morning.
    """
    sold = history.sales.sum(axis=1, dtype=np.float64)
    usable = np.nonzero(~history.flagged[:, COUNTED_HOURS].any(axis=1) & (sold > 0))[0]
    if len(usable) < settings.minimum_rows.pattern:
        raise ValueError(
            f"only {len(usable)} fully in-stock days with sales, "
            f"but the hourly pattern needs {settings.minimum_rows.pattern}"
        )
    group, sold = groups.of_day[usable], sold[usable]
    size = int(np.prod(groups.shape))
    summed = np.stack(
        [
            np.bincount(group, weights=history.sales[usable, hour] / sold, minlength=size)
            for hour in range(HOURS_PER_DAY)
        ],
        axis=1,
    ).reshape(*groups.shape, HOURS_PER_DAY)
    days = np.bincount(group, minlength=size).reshape(groups.shape)

    # From the widest group to the narrowest. Each one leans on the one before.
    extra = settings.pattern_lean_days
    overall = summed.sum(axis=(0, 1, 2)) / len(usable)
    by_category = lean(summed.sum(axis=(1, 2)), days.sum(axis=(1, 2)), overall, extra)
    by_day_type = lean(summed.sum(axis=2), days.sum(axis=2), by_category[:, None], extra)
    by_group = lean(summed, days, by_day_type[:, :, None], extra)
    return Pattern(by_day_type, by_group.reshape(size, HOURS_PER_DAY), days)
