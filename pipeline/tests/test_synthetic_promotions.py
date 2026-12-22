"""Discounts must look like the real column, invalid values included."""

import numpy as np
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.promotions import draw_discounts


def test_real_discounts_are_valid_and_last_a_whole_block(tiny_config: SyntheticConfig) -> None:
    config = tiny_config.promotions

    discounts = draw_discounts(200, 97, config, np.random.default_rng(0))

    assert discounts.shape == (200, 97)
    assert config.deepest_discount <= discounts.min() < discounts.max() == 1.0
    assert 0.5 < (discounts == 1.0).mean() < 1.0
    assert (discounts[:, : config.block_days] == discounts[:, :1]).all()
