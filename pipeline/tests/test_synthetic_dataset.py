"""The finished `tiny` dataset must follow every rule of the real files."""

from shelfsense_pipeline.schema import SALES_SCHEMA
from shelfsense_pipeline.synthetic.generate import Dataset


def test_sales_files_have_exactly_the_real_schema(tiny: Dataset) -> None:
    # Equal schemas also prove that no extra column reveals true demand.
    assert tiny.train.schema == SALES_SCHEMA
    assert tiny.eval.schema == SALES_SCHEMA
    assert list(tiny.train.schema) == list(SALES_SCHEMA)
