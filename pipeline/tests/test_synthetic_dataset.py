"""The finished `tiny` dataset must follow every rule of the real files."""

from shelfsense_pipeline.schema import SALES_SCHEMA
from shelfsense_pipeline.synthetic.generate import Dataset
from shelfsense_pipeline.synthetic.summary import summarise


def test_sales_files_have_exactly_the_real_schema(tiny: Dataset) -> None:
    # Equal schemas also prove that no extra column reveals true demand.
    assert tiny.train.schema == SALES_SCHEMA
    assert tiny.eval.schema == SALES_SCHEMA
    assert list(tiny.train.schema) == list(SALES_SCHEMA)


def test_stockouts_are_about_as_common_as_in_the_real_files(tiny: Dataset) -> None:
    shares = summarise(tiny.train)

    # Wide on purpose: these are targets for realism, not results.
    assert 0.15 < shares["hours_out_of_stock"] < 0.25
    assert 0.35 < shares["days_with_a_stockout"] < 0.55
    assert 0 < shares["days_out_all_day"] < 0.1
    assert 0.8 < shares["partly_out_days_still_out_at_closing"] < 1
    assert 0.01 < shares["flagged_hours_with_a_sale"] < 0.05
