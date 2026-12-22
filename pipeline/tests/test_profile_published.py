"""Every published fact is measured, and none is left out silently."""

from dataclasses import replace
from pathlib import Path

import pytest
from shelfsense_pipeline.profile.published import check_facts
from shelfsense_pipeline.profile.run_out import RunOut
from shelfsense_pipeline.profile.settings import Between, load_profile_settings
from shelfsense_pipeline.synthetic.generate import Dataset

CONFIG = Path(__file__).parents[2] / "config" / "profile.yaml"
RUN_OUT = RunOut(days=10, first_flagged_hour_with_a_sale=0.0749, hour_before_with_a_sale=0.9)
TOLERANCE = 1e-6


def test_every_published_fact_is_measured_and_judged(tiny: Dataset) -> None:
    settings = load_profile_settings(CONFIG)
    days = tiny.train["dt"].unique().sort().to_list()

    checked = check_facts(tiny.train.lazy(), RUN_OUT, days, TOLERANCE, settings)

    assert list(checked) == list(settings.published)
    assert checked["missing_values"].passed
    assert checked["first_flagged_hour_with_a_sale"].passed
    assert not checked["hour_before_with_a_sale"].passed
    assert len(checked["sales_in_tenths"].readings) == 3


def test_a_published_fact_that_nothing_measures_is_an_error(tiny: Dataset) -> None:
    settings = load_profile_settings(CONFIG)
    extra = replace(settings, published={**settings.published, "new_fact": Between(0, 1)})
    days = tiny.train["dt"].unique().sort().to_list()

    with pytest.raises(ValueError, match="new_fact"):
        check_facts(tiny.train.lazy(), RUN_OUT, days, TOLERANCE, extra)
