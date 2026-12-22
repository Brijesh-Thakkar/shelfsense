"""The catalogue must be a proper tree, and each store must sell part of it."""

import numpy as np
import polars as pl
from shelfsense_pipeline.synthetic.catalogue import draw_products
from shelfsense_pipeline.synthetic.config import SyntheticConfig


def test_each_category_has_exactly_one_parent(tiny_config: SyntheticConfig) -> None:
    products = draw_products(tiny_config.size, tiny_config.catalogue, np.random.default_rng(0))

    assert products["product_id"].to_list() == list(range(tiny_config.size.products))
    for child, parent in (
        ("third_category_id", "second_category_id"),
        ("second_category_id", "first_category_id"),
        ("first_category_id", "management_group_id"),
    ):
        assert products.group_by(child).agg(pl.col(parent).n_unique())[parent].max() == 1
