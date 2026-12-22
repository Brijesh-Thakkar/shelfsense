"""True demand must move with everything the real demand moves with."""

import numpy as np
import polars as pl
import pytest
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.demand import draw_levels


def test_levels_differ_by_product_and_store(tiny_config: SyntheticConfig) -> None:
    stores, products = np.divmod(np.arange(100 * 100), 100)
    series = pl.DataFrame({"store_id": stores, "product_id": products})

    levels = draw_levels(series, tiny_config.demand, np.random.default_rng(0)).reshape(100, 100)

    assert levels.min() > 0
    assert levels.mean() == pytest.approx(tiny_config.demand.daily_mean, rel=0.2)
    # Averages over 100 pairs would be nearly equal if products and stores had no effect.
    assert levels.mean(axis=0).std() > 0.2 * levels.mean()
    assert levels.mean(axis=1).std() > 0.1 * levels.mean()
