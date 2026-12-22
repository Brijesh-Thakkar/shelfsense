"""Which forecasts to build features for."""

from datetime import timedelta

import numpy as np
import polars as pl

from shelfsense_pipeline.features.build import REQUEST
from shelfsense_pipeline.features.panel import Panel
from shelfsense_pipeline.features.settings import FeatureSettings


def training_requests(panel: Panel, settings: FeatureSettings) -> pl.DataFrame:
    """One request per series and target day, each with its own random horizon (FC-2).

    The first target day is late enough for every horizon to have `min_history_days` of history.
    Otherwise the first days would hold short horizons only.
    """
    history = panel.history
    first = settings.min_history_days - 1 + settings.max_horizon
    if first >= history.days:
        raise ValueError(f"{history.days} days are too few to make training rows")
    targets = pl.DataFrame(
        {"target": [history.first_day + timedelta(days=day) for day in range(first, history.days)]}
    )
    rows = history.series.join(targets, how="cross", maintain_order="left_right")
    rng = np.random.default_rng(settings.horizon_seed)
    horizon = rng.integers(1, settings.max_horizon, size=rows.height, endpoint=True)
    return rows.with_columns(horizon=pl.Series(horizon)).select(
        *("store_id", "product_id"),
        as_of=pl.col("target") - pl.duration(days="horizon"),
        horizon=pl.col("horizon").cast(REQUEST["horizon"]),
    )
