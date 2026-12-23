"""S and P: what a day showed, and the share of a usual day that this holds. See decision 0010."""

import numpy as np

from shelfsense_pipeline.recovery.history import TOTAL_SALES, Floats, History, Ints
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.schema import HOURS_PER_DAY


def measure_exposure(
    history: History,
    shares: Floats,
    group: Ints,
    last_hour_exposure: float,
    settings: RecoverySettings,
) -> tuple[Floats, Floats]:
    """S and P of every day. `shares` has a line per group, and `group` is the group of each day.

    It adds up what is hidden, not what is seen. So a day without a hidden hour has exactly its own
    sales and a share of exactly 1, with no rounding.
    """
    flagged = history.flagged.copy()
    flagged[:, list(settings.always_observed_hours)] = False
    hidden_sales = np.zeros(len(flagged))
    hidden_share = np.zeros(len(flagged))
    # Hour by hour, because a full table of shares by day and hour would need a lot of memory.
    for hour in range(HOURS_PER_DAY):
        out = flagged[:, hour]
        hidden = out.astype(np.float64)
        if hour + 1 < HOURS_PER_DAY:
            hidden[~out & flagged[:, hour + 1]] = 1 - last_hour_exposure
        hidden_share += hidden * shares[group, hour]
        hidden_sales += out * history.sales[:, hour]

    nothing_seen = flagged.all(axis=1)
    total = history.days[TOTAL_SALES].to_numpy()
    observed_sales = np.where(nothing_seen, 0, np.maximum(total - hidden_sales, 0))
    observed_share = np.where(nothing_seen, 0, np.clip(1 - hidden_share, 0, 1))
    return observed_sales, observed_share
