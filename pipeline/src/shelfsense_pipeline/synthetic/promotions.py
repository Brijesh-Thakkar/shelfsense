"""Discounts and promotional activity, by series and day."""

import numpy as np

from shelfsense_pipeline.synthetic.config import PromotionConfig
from shelfsense_pipeline.synthetic.types import Floats, Ints


def draw_discounts(
    series: int, days: int, config: PromotionConfig, rng: np.random.Generator
) -> Floats:
    """The price customers really pay, as a share of full price. It changes once per block."""
    shape = (series, -(-days // config.block_days))
    depth = rng.uniform(config.deepest_discount, config.lightest_discount, shape)
    blocks = np.where(rng.random(shape) < config.promoted_share, depth, 1.0)
    return np.repeat(blocks, config.block_days, axis=1)[:, :days].round(config.decimals)


def record_discounts(
    discounts: Floats, config: PromotionConfig, rng: np.random.Generator
) -> Floats:
    """The discount as the dataset shows it: a few are wrongly 0, and a few are above 1."""
    luck = rng.random(discounts.shape)
    too_high = rng.uniform(1.0, config.highest_mistake, discounts.shape).round(config.decimals)
    is_zero = luck < config.zero_share
    is_high = ~is_zero & (luck < config.zero_share + config.above_one_share)
    return np.select([is_zero, is_high], [0.0, too_high], discounts)


def draw_activity(discounts: Floats, config: PromotionConfig, rng: np.random.Generator) -> Ints:
    """1 on days with promotional activity, which is likelier when the price is cut."""
    share = np.where(
        discounts < 1.0, config.activity_share_discounted, config.activity_share_full_price
    )
    return (rng.random(discounts.shape) < share).astype(np.int64)
