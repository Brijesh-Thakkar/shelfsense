"""Settings come from the YAML file, and mistakes in it are loud."""

from pathlib import Path

import pytest
from shelfsense_pipeline.dataset.settings import load_settings

CONFIG = Path(__file__).parents[2] / "config" / "data.yaml"


def test_the_periods_are_the_ninety_and_seven_days_of_the_prd() -> None:
    periods = load_settings(CONFIG).validation.periods
    train, test = periods["train"].days(), periods["eval"].days()

    assert (len(train), train[0], train[-1]) == (90, "2024-03-28", "2024-06-25")
    assert (len(test), test[0], test[-1]) == (7, "2024-06-26", "2024-07-02")


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("chunk_bytes:", "chunks:", TypeError),
        ("sum_tolerance:", "tolerance:", TypeError),
        ("products:", "items:", TypeError),
        ("avg_humidity:", "humidity:", ValueError),
    ],
)
def test_a_misspelt_setting_is_rejected(
    tmp_path: Path, old: str, new: str, error: type[Exception]
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(CONFIG.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")

    with pytest.raises(error, match=new.removesuffix(":")):
        load_settings(bad)
