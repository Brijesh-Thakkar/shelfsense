"""The manifest pins the dataset, so a mistake in it must be loud."""

import json
from pathlib import Path
from typing import Any

import pytest
from shelfsense_pipeline.dataset.manifest import load_manifest

MANIFEST = Path(__file__).parents[2] / "data" / "manifest.json"


def test_the_address_uses_the_pinned_commit() -> None:
    manifest = load_manifest(MANIFEST)

    assert manifest.url("eval") == (
        "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"
        f"/resolve/{manifest.revision}/data/eval.parquet"
    )


@pytest.mark.parametrize("where", [(), ("files",), ("files", "train")])
@pytest.mark.parametrize("change", ["missing", "unknown"])
def test_missing_and_unknown_fields_are_refused(
    tmp_path: Path, where: tuple[str, ...], change: str
) -> None:
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    part = raw
    for key in where:
        part = part[key]
    if change == "missing":
        part.popitem()
    else:
        part["extra"] = 1
    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match=rf"{change} fields \['\w+'\]"):
        load_manifest(bad)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "main"),
        ("source", "https://example.com/datasets/a/b"),
        ("source", "http://huggingface.co/datasets/a/b"),
        ("license", ""),
        ("files", []),
        ("path", "../train.parquet"),
        ("path", "data/../../train.parquet"),
        ("sha256", "abc"),
        ("bytes", 0),
        ("bytes", "106436287"),
        ("rows", True),
        ("rows", 1.5),
    ],
)
def test_badly_formed_values_are_refused(tmp_path: Path, field: str, value: Any) -> None:
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    part = raw if field in raw else raw["files"]["train"]
    part[field] = value
    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        load_manifest(bad)
