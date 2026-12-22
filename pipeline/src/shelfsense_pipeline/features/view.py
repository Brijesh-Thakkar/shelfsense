"""All that a feature function may see on one `as_of` date. See docs/decisions/0007 and 0008."""

from collections.abc import Mapping
from datetime import date
from typing import Final

import numpy as np

from shelfsense_pipeline.features.clean import FULL_PRICE
from shelfsense_pipeline.features.panel import PLAN_COLUMNS, Array, Grid, Panel


class NotKnownYetError(LookupError):
    """A feature asked for something that nobody knows on `as_of`."""


def last_valid_discount(discount: Array) -> Array:
    """The latest discount that is not missing, for each series. Full price when there is none."""
    known = ~np.isnan(discount)
    latest = discount.shape[1] - 1 - np.argmax(known[:, ::-1], axis=1)
    found = np.take_along_axis(discount, latest[:, None], axis=1)[:, 0]
    return np.where(known.any(axis=1), found, np.float32(FULL_PRICE))


def cut_plan(plan: Grid, as_of: date, days_ahead: int, stand_in: Array) -> Mapping[str, Array]:
    """The planned columns for the days ahead, with NaN for days that the plan does not reach.

    A planned discount of 0 is replaced by `stand_in`, and nothing shows that this happened.
    """
    start = plan.position(as_of) + 1
    cut = {}
    for name in PLAN_COLUMNS:
        values = plan.values[name][:, start : start + days_ahead].astype(np.float32)
        if name == "discount":
            values = np.where(np.isnan(values), stand_in[:, None], values)
        unknown = np.full((len(values), days_ahead - values.shape[1]), np.nan, dtype=np.float32)
        cut[name] = np.concatenate([values, unknown], axis=1)
    return cut


class View:
    """Two doors: `history` up to `as_of`, and `plan` for the days after it.

    The view owns copies of those days only and keeps no reference to the panel. So a feature
    function cannot reach later days, even through private names.
    """

    __slots__: Final = ("_history", "_plan", "as_of", "days_known")

    def __init__(self, panel: Panel, as_of: date, days_ahead: int) -> None:
        last = panel.history.position(as_of)
        if not 0 <= last < panel.history.days:
            raise ValueError(f"as_of {as_of} is outside the history")
        self.as_of = as_of
        self.days_known = last + 1
        self._history = {
            name: values[:, : self.days_known].copy()
            for name, values in panel.history.values.items()
        }
        stand_in = last_valid_discount(self._history["discount"])
        self._plan = cut_plan(panel.plan, as_of, days_ahead, stand_in)
        # Features share these arrays, so none of them may change one.
        for values in (*self._history.values(), *self._plan.values()):
            values.setflags(write=False)

    def history(self, name: str) -> Array:
        """One column with a line per series and a column per day. The last column is `as_of`."""
        return self._history[name]

    def plan(self, name: str) -> Array:
        """One planned column. The first column is the day after `as_of`."""
        if name not in PLAN_COLUMNS:
            raise NotKnownYetError(f"{name} is not known for days after as_of ({self.as_of})")
        return self._plan[name]
