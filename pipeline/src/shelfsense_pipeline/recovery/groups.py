"""The group of each day: category, working or non-working day, and store cluster."""

from dataclasses import dataclass
from typing import Final

import numpy as np

from shelfsense_pipeline.recovery.history import TOTAL_SALES, History, Ints

CATEGORY: Final = "first_category_id"
DAY_TYPES: Final = ("working", "non-working")


def store_clusters(history: History, clusters: int) -> Ints:
    """The cluster of each day's store: 0 for the smallest stores by total sales up to the cutoff.

    Each cluster gets the same number of stores. Stores with equal sales always share one.
    """
    _, store = np.unique(history.days["store_id"].to_numpy(), return_inverse=True)
    volume = np.bincount(store, weights=history.days[TOTAL_SALES].to_numpy())
    # How many stores sell less than this one.
    rank = np.searchsorted(np.sort(volume), volume)
    cluster: Ints = (rank * clusters // len(volume))[store]
    return cluster


@dataclass(frozen=True, slots=True)
class Groups:
    """`of_day` is the number of each day's group: a position in a table of the given `shape`."""

    categories: Ints
    shape: tuple[int, int, int]
    of_day: Ints


def make_groups(history: History, clusters: int) -> Groups:
    categories, category = np.unique(history.days[CATEGORY].to_numpy(), return_inverse=True)
    day_type = history.days["non_working_day"].to_numpy()
    shape = (len(categories), len(DAY_TYPES), clusters)
    place = (category, day_type, store_clusters(history, clusters))
    return Groups(categories, shape, np.ravel_multi_index(place, shape).astype(np.int64))
