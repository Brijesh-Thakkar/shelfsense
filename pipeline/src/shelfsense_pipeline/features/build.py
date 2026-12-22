"""The one way to build features, for training and for live forecasts."""

from typing import Final

import numpy as np
import polars as pl

from shelfsense_pipeline.features.families import FAMILIES, Ask
from shelfsense_pipeline.features.panel import SERIES, Array, Panel
from shelfsense_pipeline.features.settings import FeatureSettings
from shelfsense_pipeline.features.view import View

REQUEST: Final = pl.Schema(
    {"store_id": pl.Int32(), "product_id": pl.Int32(), "as_of": pl.Date(), "horizon": pl.Int32()}
)
RAW_SALES: Final = "sale_amount"


def find_lines(panel: Panel, requests: pl.DataFrame) -> Array:
    """The line of each request's series in the panel."""
    lines = requests.select(SERIES).join(
        panel.history.series.with_row_index("line"), on=SERIES, how="left", maintain_order="left"
    )["line"]
    if unknown := lines.null_count():
        raise ValueError(f"{unknown} requests are for a series that is not in the data")
    return lines.to_numpy()


def check_targets(panel: Panel, requests: pl.DataFrame, max_horizon: int) -> None:
    if not requests["horizon"].is_between(1, max_horizon).all():
        raise ValueError(f"horizon must be from 1 to {max_horizon}")
    target = requests["as_of"].to_numpy() + requests["horizon"].to_numpy()
    position = (target - np.datetime64(panel.plan.first_day)).astype(np.int64)
    if unplanned := int(((position < 0) | (position >= panel.plan.days)).sum()):
        raise ValueError(f"{unplanned} requests have a target day that is not in the plan")


def build_features(
    panel: Panel, requests: pl.DataFrame, settings: FeatureSettings, demand: str = RAW_SALES
) -> pl.DataFrame:
    """The requests in the same order, followed by one 32-bit column per feature.

    Each `as_of` date gets its own `View`, whether one date is asked for or all of them. So a big
    build cannot give other values than a small one.
    """
    requests = requests.select(pl.col(name).cast(dtype) for name, dtype in REQUEST.items())
    if requests.is_empty() or any(requests.null_count().row(0)):
        raise ValueError("the requests are empty or have missing values")
    check_targets(panel, requests, settings.max_horizon)
    lines, horizons = find_lines(panel, requests), requests["horizon"].to_numpy()

    built = {name: np.empty(requests.height, dtype=np.float32) for name in settings.descriptions}
    for (as_of,), places in requests.select("as_of").with_row_index("place").group_by("as_of"):
        rows = places["place"].to_numpy()
        view = View(panel, as_of, settings.max_horizon)
        ask = Ask(lines[rows], horizons[rows], demand)
        for family, listed in settings.features.items():
            found = FAMILIES[family](view, ask, settings)
            if found.keys() != listed.keys():
                wrong = sorted(found.keys() ^ listed.keys())
                raise ValueError(f"{family} and its list in the settings differ: {wrong}")
            for name, values in found.items():
                built[name][rows] = values
    return requests.with_columns(pl.Series(name, values) for name, values in built.items())
