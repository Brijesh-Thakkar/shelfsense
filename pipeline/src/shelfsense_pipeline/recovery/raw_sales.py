"""R0: raw sales, with no recovery."""

from typing import Final

import polars as pl

from shelfsense_pipeline.recovery.method import Estimate, Evidence
from shelfsense_pipeline.recovery.settings import RecoverySettings

ACTUAL_SALES: Final = "actual_sales"


def raw_sales(evidence: Evidence, _: RecoverySettings) -> Estimate:
    basis = pl.repeat(ACTUAL_SALES, len(evidence.actual_sales), eager=True)
    return Estimate(evidence.actual_sales, basis)
