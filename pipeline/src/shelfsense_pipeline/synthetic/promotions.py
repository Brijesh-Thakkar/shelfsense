"""Discounts and promotional activity, by series and day."""

import numpy as np

from shelfsense_pipeline.synthetic.config import PromotionConfig
from shelfsense_pipeline.synthetic.types import Floats


def draw_discounts(
    series: int, days: int, config: PromotionConfig, rng: np.random.Generator
) -> Floats:
    """The price customers really pay, as a share of full price. It changes once per block."""
    shape = (series, -(-days // config.block_days))
    depth = rng.uniform(config.deepest_discount, config.lightest_discount, shape)
    blocks = np.where(rng.random(shape) < config.promoted_share, depth, 1.0)
    return np.repeat(blocks, config.block_days, axis=1)[:, :days].round(config.decimals)
