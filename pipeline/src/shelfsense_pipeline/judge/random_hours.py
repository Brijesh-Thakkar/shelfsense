"""Hide hours at random, with the masks of the official code. See decision 0014.

It follows `mimic_missing` in `latent_demand_recovery/exp/data/generate_data.py` of
https://github.com/Dingdong-Inc/frn-50k-baseline, at commit 8af694a. Sales play no part in it.
"""

import numpy as np

from shelfsense_pipeline.judge.settings import RandomHours
from shelfsense_pipeline.recovery.history import Bools
from shelfsense_pipeline.schema import COUNTED_HOURS


def hide_blocks(full: Bools, settings: RandomHours, rng: np.random.Generator) -> Bools:
    """Which whole days are hidden, in runs of in-stock days. The axes are days and series."""
    hidden = np.zeros_like(full)
    run = np.zeros(full.shape[1], dtype=np.int64)
    for day in range(len(full)):
        # How many days in a row, up to this one, were in stock.
        run = np.where(full[day], run + 1, 0)
        if day <= settings.longest_block:
            continue
        length = rng.integers(
            settings.shortest_block, settings.longest_block, len(run), endpoint=True
        )
        chance = settings.missing_rate * settings.block_chance
        ends = (length < run) & (rng.random(len(run)) < chance)
        # The day itself stays visible, and so does the day where the block would begin.
        for back in range(1, settings.longest_block):
            hidden[day - back] |= ends & (back < length)
    return hidden


def hide_parts(full: Bools, hours: int, settings: RandomHours, rng: np.random.Generator) -> Bools:
    """Which hours of in-stock days are hidden: from an hour to closing, or from opening to one."""
    chosen = full & (rng.random(full.shape) < settings.missing_rate)
    start = rng.integers(0, int(hours * (1 - settings.missing_rate)), full.shape)[..., None]
    to_closing = (rng.random(full.shape) <= 0.5)[..., None]
    hour = np.arange(hours)
    # The official code hides `hours - start` too, so a morning part is one hour longer.
    hidden: Bools = chosen[..., None] & np.where(to_closing, hour >= start, hour <= hours - start)
    return hidden


def random_hours(flagged: Bools, settings: RandomHours, rng: np.random.Generator) -> Bools:
    """The hours to hide in one window. The axes of both arrays are days, series and hours.

    Only days with no flag in hours 6 to 21 are touched, and only in those hours.
    """
    counted = flagged[:, :, COUNTED_HOURS]
    full = ~counted.any(axis=2)
    gone = np.zeros_like(flagged)
    gone[:, :, COUNTED_HOURS] = (
        hide_parts(full, counted.shape[2], settings, rng)
        | hide_blocks(full, settings, rng)[..., None]
    )
    return gone
