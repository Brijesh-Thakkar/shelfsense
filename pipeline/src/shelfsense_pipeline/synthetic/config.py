"""Typed settings, read from `config/synthetic.yaml`."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class SizeConfig:
    cities: int
    stores: int
    products: int
    min_products: int
    max_products: int


@dataclass(frozen=True, slots=True)
class CalendarConfig:
    first_day: date
    train_days: int
    eval_days: int
    weekday_holidays: Sequence[date]


@dataclass(frozen=True, slots=True)
class WeatherConfig:
    rainy_share: float
    rain_mean: float
    temperature_first_day: float
    temperature_last_day: float
    temperature_spread: float
    humidity_mean: float
    humidity_spread: float
    humidity_max: float
    wind_mean: float
    wind_spread: float
    decimals: int


@dataclass(frozen=True, slots=True)
class CatalogueConfig:
    management_groups: int
    first_categories: int
    second_per_first: int
    third_per_second: int


@dataclass(frozen=True, slots=True)
class PromotionConfig:
    block_days: int
    promoted_share: float
    deepest_discount: float
    lightest_discount: float
    decimals: int
    zero_share: float
    above_one_share: float
    highest_mistake: float
    activity_share_full_price: float
    activity_share_discounted: float


@dataclass(frozen=True, slots=True)
class DemandConfig:
    daily_mean: float
    product_spread: float
    store_spread: float
    series_spread: float
    growth: float
    weekday_factors: Sequence[float]
    discount_elasticity: float
    hour_weights: Sequence[float]
    day_shape: float
    hour_shape: float
    uneven_day_share: float


@dataclass(frozen=True, slots=True)
class QuantityConfig:
    units_per_item: int
    units_per_step: int


@dataclass(frozen=True, slots=True)
class StockConfig:
    cover_median: float
    cover_spread: float
    follows_busy_days: float
    empty_morning_share: float
    restock_share: float
    restock_first_hour: int
    restock_last_hour: int
    restock_cover: float
    leak_share: float
    leak_max_steps: int


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    seed: int
    size: SizeConfig
    calendar: CalendarConfig
    weather: WeatherConfig
    catalogue: CatalogueConfig
    promotions: PromotionConfig
    demand: DemandConfig
    quantity: QuantityConfig
    stock: StockConfig


def load_config(path: Path, size: str) -> SyntheticConfig:
    """Read the settings for one size. A missing or misspelt setting is an error."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sizes = raw["sizes"]
    if size not in sizes:
        raise ValueError(f"Unknown size {size!r}. Choose from: {', '.join(sizes)}")
    return SyntheticConfig(
        seed=raw["seed"],
        size=SizeConfig(**sizes[size]),
        calendar=CalendarConfig(**raw["calendar"]),
        weather=WeatherConfig(**raw["weather"]),
        catalogue=CatalogueConfig(**raw["catalogue"]),
        promotions=PromotionConfig(**raw["promotions"]),
        demand=DemandConfig(**raw["demand"]),
        quantity=QuantityConfig(**raw["quantity"]),
        stock=StockConfig(**raw["stock"]),
    )
