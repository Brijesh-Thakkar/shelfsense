"""The catalogue must be a proper tree, and each store must sell part of it."""

import numpy as np
import polars as pl
from shelfsense_pipeline.synthetic.catalogue import draw_products, draw_series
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


def test_each_store_sells_part_of_the_catalogue_once(tiny_config: SyntheticConfig) -> None:
    size, rng = tiny_config.size, np.random.default_rng(0)
    products = draw_products(size, tiny_config.catalogue, rng)

    series = draw_series(size, products, rng)

    assert not series.select("store_id", "product_id").is_duplicated().any()
    assert series.null_count().sum_horizontal().item() == 0
    per_store = series.group_by("store_id").agg(pl.len(), pl.col("city_id").n_unique())
    assert per_store.height == size.stores
    assert per_store["len"].is_between(size.min_products, size.max_products).all()
    assert per_store["city_id"].max() == 1
    assert series["city_id"].n_unique() == size.cities
