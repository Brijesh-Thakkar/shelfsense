"""Arrays must land in the right row, hour and unit."""

from datetime import date

import numpy as np
import polars as pl
from shelfsense_pipeline.synthetic.config import SyntheticConfig
from shelfsense_pipeline.synthetic.tables import TRUE_DEMAND_SCHEMA, list_rows, true_demand_table

SERIES = pl.DataFrame({"store_id": [0, 1], "product_id": [7, 3]})
DAYS = [date(2024, 3, 28), date(2024, 3, 29)]


def test_true_demand_lands_in_its_own_row_and_hour(tiny_config: SyntheticConfig) -> None:
    demand = np.zeros((2, 2, 24), dtype=np.int64)
    demand[1, 0, 5] = 130  # hundredths of an item
    demand[1, 0, 6] = 20

    table = true_demand_table(list_rows(SERIES, DAYS), demand, tiny_config.quantity)

    assert table.schema == TRUE_DEMAND_SCHEMA
    assert table["dt"].to_list() == ["2024-03-28", "2024-03-29"] * 2
    assert table["demand_amount"].to_list() == [0, 0, 1.5, 0]
    row = table.filter(store_id=1, product_id=3, dt="2024-03-28")
    assert row["hours_demand"].item().to_list() == [0] * 5 + [1.3, 0.2] + [0] * 17
