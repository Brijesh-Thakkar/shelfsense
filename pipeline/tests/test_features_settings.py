"""The feature list stays small and described (FC-3)."""

from pathlib import Path

import pytest
import yaml
from shelfsense_pipeline.features.settings import load_feature_settings

CONFIG = Path(__file__).parents[2] / "config" / "features.yaml"


def test_the_real_list_has_at_most_60_described_features() -> None:
    settings = load_feature_settings(CONFIG)

    assert settings.max_features == 60
    assert len(settings.descriptions) <= 60
    assert all(text.strip() for text in settings.descriptions.values())


@pytest.mark.parametrize(
    ("features", "problem"),
    [
        ({"a": {f"f{number}": "text" for number in range(61)}}, "61 features are listed"),
        ({"a": {"f": None}}, "f needs a description of one line"),
        ({"a": {"f": "  "}}, "f needs a description of one line"),
        ({"a": {"f": "one\ntwo"}}, "f needs a description of one line"),
        ({"a": {"f": "text"}, "b": {"f": "text"}}, "listed in two families"),
    ],
)
def test_a_bad_list_is_refused(tmp_path: Path, features: object, problem: str) -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) | {"features": features}
    path = tmp_path / "features.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match=problem):
        load_feature_settings(path)
