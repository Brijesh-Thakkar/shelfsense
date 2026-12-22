"""Pretend run-outs: sell a pretend stock hour by hour until it is gone (REC-5)."""

from dataclasses import dataclass

import numpy as np

from shelfsense_pipeline.recovery.history import Bools, Floats


@dataclass(frozen=True, slots=True)
class Hiding:
    """What is left to see. One line per day and one column per hour.

    `gone` marks the hours that the judge flags. `sales` holds the sales that stay visible.
    """

    sales: Floats
    gone: Bools


def run_out(sales: Floats, stock: Floats) -> Hiding:
    """The shop sells until the stock is gone, and nothing is restocked.

    The hour it runs out keeps the sales that the stock covered, and is not flagged. Every later
    hour is flagged and sells nothing. A day that starts with no stock is flagged from hour 0.
    Infinite stock hides nothing.
    """
    stock = stock[:, None]
    sold = np.cumsum(sales, axis=1)
    before = np.concatenate([np.zeros_like(stock), sold[:, :-1]], axis=1)
    gone = before >= stock
    left = np.where(gone, 0, stock - before)
    # An hour that the stock covers keeps its exact sales, without any rounding.
    return Hiding(np.where(sold <= stock, np.where(gone, 0, sales), left), gone)
