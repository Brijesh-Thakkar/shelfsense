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


def draw_series(size: SizeConfig, products: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """One row per store and product it sells, sorted. Each store has its own range size."""
    ranges = []
    for store in range(size.stores):
        count = rng.integers(size.min_products, size.max_products, endpoint=True)
        chosen = np.sort(rng.choice(size.products, count, replace=False))
        ranges.append(
            pl.DataFrame({"product_id": chosen}).select(
                pl.lit(store % size.cities, pl.Int64).alias("city_id"),
                pl.lit(store, pl.Int64).alias("store_id"),
                "product_id",
            )
        )
    return pl.concat(ranges).join(products, on="product_id", how="left", maintain_order="left")
