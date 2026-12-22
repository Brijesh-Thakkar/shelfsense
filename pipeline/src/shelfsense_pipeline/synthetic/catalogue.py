"""Which products exist, and which stores sell them."""

import numpy as np
import polars as pl

from shelfsense_pipeline.synthetic.config import CatalogueConfig, SizeConfig


def draw_products(
    size: SizeConfig, config: CatalogueConfig, rng: np.random.Generator
) -> pl.DataFrame:
    """One row per product with its place in the category tree."""
    seconds = config.first_categories * config.second_per_first
    third = rng.integers(seconds * config.third_per_second, size=size.products)
    second = third // config.third_per_second
    first = second // config.second_per_first
    return pl.DataFrame(
        {
            "management_group_id": first % config.management_groups,
            "first_category_id": first,
            "second_category_id": second,
            "third_category_id": third,
            "product_id": np.arange(size.products),
        }
    )
