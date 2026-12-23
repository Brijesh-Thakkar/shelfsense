"""B1, Similar Scenario Average: a weighted average of the history of a series.

Ported from the official code of the dataset by Dingdong-Inc, licensed under Apache-2.0:
https://github.com/Dingdong-Inc/frn-50k-baseline at 8af694a09a5a427d1d50648d348c022565a781f2.
This version is changed. docs/decisions/0022 lists every difference.

A day weighs more when it is recent, of the same kind as the target day, and had the same price.
"""

from datetime import timedelta
from typing import Final

import numpy as np

from shelfsense_pipeline.features.build import RAW_SALES
from shelfsense_pipeline.features.clean import FULL_PRICE
from shelfsense_pipeline.features.view import View
from shelfsense_pipeline.forecast.settings import SimilarDays
from shelfsense_pipeline.recovery.history import Bools, Floats, Ints

# The kinds of a day are its weekday from 0 for Monday to 4 for Friday, or this for a free day.
FREE: Final = 5
KINDS: Final = 6


def day_kinds(view: View, days_ahead: int, settings: SimilarDays) -> Ints:
    """One kind per series and day, for the known days and then the days ahead.

    A working day on a weekend counts as a Monday, as in the official code.
    """
    free: Bools = np.concatenate(
        [view.history("non_working_day"), view.plan("non_working_day")[:, :days_ahead]], axis=1
    ).astype(np.bool_)
    first = view.as_of - timedelta(days=view.days_known - 1)
    dates = [first + timedelta(days=day) for day in range(free.shape[1])]
    free = free & np.array([day not in settings.treated_as_working for day in dates])
    weekday = np.array([day.weekday() for day in dates])
    kinds: Ints = np.where(free, FREE, np.where(weekday >= FREE, 0, weekday))
    return kinds


def filled(discount: Floats) -> Floats:
    """A missing discount becomes the last valid one before it, or the full price."""
    days = np.broadcast_to(np.arange(discount.shape[1]), discount.shape)
    latest = np.maximum.accumulate(np.where(np.isnan(discount), -1, days), axis=1)
    found = np.take_along_axis(discount, np.maximum(latest, 0), axis=1)
    return np.where(latest < 0, FULL_PRICE, found)


def kind_ratios(sales: Floats, kinds: Ints, smallest_average: float) -> Floats:
    """How much one kind of day sells for each unit of another: the median over all series.

    A kind that the history does not hold has no ratio. It gets 1, so nothing is adjusted.
    """
    average = np.full((len(sales), KINDS), np.nan)
    for kind in range(KINDS):
        same = kinds == kind
        days = same.sum(axis=1)
        total = np.where(same, sales, 0).sum(axis=1)
        np.divide(total, days, out=average[:, kind], where=days > 0)
    average += smallest_average
    ratios = np.ones((KINDS, KINDS))
    for one in range(KINDS):
        for other in range(KINDS):
            found = average[:, one] / average[:, other]
            found = found[np.isfinite(found)]
            if len(found):
                ratios[one, other] = np.median(found)
    return ratios


def similar_scenario_average(view: View, settings: SimilarDays) -> Floats:
    """One number per series and day ahead."""
    sales = view.history(RAW_SALES).astype(np.float64)
    past_price, planned = filled(view.history("discount")), view.plan("discount")
    known, days_ahead = view.days_known, planned.shape[1]
    kinds = day_kinds(view, days_ahead, settings)
    past, ahead = kinds[:, :known], kinds[:, known:]
    ratios = kind_ratios(sales, past, settings.smallest_average)
    age = (known - np.arange(known)) / settings.days_per_step
    nearest, furthest = settings.distance.min, settings.distance.max

    found = np.empty((len(sales), days_ahead))
    for day in range(days_ahead):
        target = ahead[:, day, None]
        both_or_neither_free = (target == FREE) == (past == FREE)
        distance = age + settings.same * both_or_neither_free
        distance += settings.free_for_working * ((target != FREE) & (past == FREE))
        distance += settings.same * (target == past)
        distance = np.clip(distance, nearest, furthest)
        price = 1 - np.abs(planned[:, day, None] - past_price)
        score = (furthest - distance) * price**2
        # Taking off the highest score changes no weight, and keeps the numbers small.
        weight = np.exp(score - score.max(axis=1, keepdims=True))
        weight /= weight.sum(axis=1, keepdims=True)
        found[:, day] = (weight * ratios[target, past] * sales).sum(axis=1)
    return found
