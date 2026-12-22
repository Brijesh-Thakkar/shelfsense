"""Settings come from the YAML file, and mistakes in it are loud."""

from pathlib import Path

import pytest
from shelfsense_pipeline.synthetic.config import load_config

CONFIG = Path(__file__).parents[2] / "config" / "synthetic.yaml"


def test_small_is_bigger_than_tiny() -> None:
    tiny, small = load_config(CONFIG, "tiny"), load_config(CONFIG, "small")

    assert small.size.stores > tiny.size.stores
    assert small.size.products > tiny.size.products
    assert small.seed == tiny.seed


def test_an_unknown_size_names_the_valid_ones() -> None:
    with pytest.raises(ValueError, match=r"'huge'.*tiny, small"):
        load_config(CONFIG, "huge")


def test_a_misspelt_setting_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(CONFIG.read_text(encoding="utf-8").replace("stores:", "shops:"))

    with pytest.raises(TypeError, match="shops"):
        load_config(bad, "tiny")
