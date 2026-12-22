"""Low, medium and high demand: thirds of the series, from days before every validation fold."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import polars as pl
import yaml

from shelfsense_pipeline.dataset.validate import SERIES

TIER_CUTS: Final = Path("config/tiers.yaml")
TIERS: Final = ("low", "medium", "high")

HEADER: Final = """\
# Demand tiers, written once by `make tiers`. Do not edit or rebuild them after seeing a result.
# A series is low up to `low_max` average daily sales, medium up to `medium_max`, and high above it.
# Averages use fully in-stock days within these days only, which end before every validation fold.
"""


@dataclass(frozen=True, slots=True)
class TierCuts:
    first_day: int
    last_day: int
    low_max: float
    medium_max: float


def series_levels(rows: pl.LazyFrame, days: Sequence[str], decimals: int) -> pl.DataFrame:
    """Average daily sales of each series on its days with no stockout from hour 6 to 21.

    A series without such a day uses all its days instead, and is marked in `used_all_days`.
    Rounding removes the tiny differences that come from adding floats in another order.
    """
    sales = pl.col("sale_amount")
    in_stock = pl.col("stock_hour6_22_cnt") == 0
    return (
        rows.filter(pl.col("dt").is_in(days))
        .group_by(SERIES)
        .agg(
            level=pl.coalesce(sales.filter(in_stock).mean(), sales.mean()).round(decimals),
            used_all_days=~in_stock.any(),
        )
        .sort(SERIES)
        .collect(engine="streaming")
    )


def find_cuts(levels: pl.DataFrame, first_day: int, last_day: int) -> TierCuts:
    """The levels that end the first and the second third of the series."""
    level = levels["level"].sort()
    third = level.len() / 3
    # The last series of each third. Series with the same level always share a tier.
    ends = [max(round(third * part) - 1, 0) for part in (1, 2)]
    return TierCuts(first_day, last_day, low_max=level[ends[0]], medium_max=level[ends[1]])


def tier(cuts: TierCuts) -> pl.Expr:
    level, (low, medium, high) = pl.col("level"), TIERS
    return (
        pl.when(level <= cuts.low_max)
        .then(pl.lit(low))
        .when(level <= cuts.medium_max)
        .then(pl.lit(medium))
        .otherwise(pl.lit(high))
    )


def save_cuts(cuts: TierCuts, path: Path) -> None:
    """Write the file once. An existing file is never replaced."""
    with path.open("x", encoding="utf-8") as file:
        file.write(HEADER + yaml.safe_dump(asdict(cuts), sort_keys=False))


def load_cuts(path: Path) -> TierCuts:
    return TierCuts(**yaml.safe_load(path.read_text(encoding="utf-8")))
