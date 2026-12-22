"""Discounts must look like the real column, invalid values included."""

import numpy as np
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.promotions import draw_activity, draw_discounts, record_discounts


def test_real_discounts_are_valid_and_last_a_whole_block(tiny_config: SyntheticConfig) -> None:
    config = tiny_config.promotions

    discounts = draw_discounts(200, 97, config, np.random.default_rng(0))

    assert discounts.shape == (200, 97)
    assert config.deepest_discount <= discounts.min() < discounts.max() == 1.0
    assert 0.5 < (discounts == 1.0).mean() < 1.0
    assert (discounts[:, : config.block_days] == discounts[:, :1]).all()


def test_a_few_recorded_discounts_are_invalid(tiny_config: SyntheticConfig) -> None:
    real = np.full((400, 97), 0.8)

    recorded = record_discounts(real, tiny_config.promotions, np.random.default_rng(0))

    assert 0 < (recorded == 0).mean() < 0.01
    assert 0 < (recorded > 1).mean() < 0.01
    assert (recorded == real).mean() > 0.98


def test_activity_is_likelier_with_a_discount(tiny_config: SyntheticConfig) -> None:
    discounts = np.repeat([[1.0], [0.7]], 2000, axis=1)

    activity = draw_activity(discounts, tiny_config.promotions, np.random.default_rng(0))

    assert set(np.unique(activity)) == {0, 1}
    assert activity[1].mean() > activity[0].mean() > 0
